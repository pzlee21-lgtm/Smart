"""
Flask REST API for SmartPharma RAG backend.
Main entry point that orchestrates pre-processing, retrieval, and LLM generation.
"""
import re
from typing import List, Dict, Any
import time
import json
from flask import Flask, request, jsonify, make_response

from config import (
    TOP_K, OLLAMA_MODEL,
    FLASK_HOST, FLASK_PORT, FLASK_DEBUG,
    ALLOWED_SOURCES
)
from vector_store import build_or_load_store
from prompt_builder import make_prompt, ensure_verification_line, fix_references, normalize_frequency_to_hours
from llm_client import call_ollama
from drug_database import (
    resolve_drug_name, get_drug_class, get_drug_info,
    is_supportive_care, check_ingredient_duplication,
    check_class_overlap, check_max_dose_safety, DrugClass
)

# Initialize CORS if available
try:
    from flask_cors import CORS
    _HAS_CORS = True
except ImportError:
    _HAS_CORS = False

from reranker import hybrid_rerank

# =========================
# Initialize Flask app
# =========================
app = Flask(__name__)

if _HAS_CORS:
    CORS(app, resources={r"/*": {"origins": "*"}})


@app.after_request
def add_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


# =========================
# Load vector store
# =========================
print("Initializing vector store...")
STORE = build_or_load_store()
print(f"Vector store ready with {len(STORE.texts)} documents")


# =========================
# Routes
# =========================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "docs": len(STORE.texts),
        "model": OLLAMA_MODEL
    })

def _norm(text: str) -> str:
    """Lowercase + normalize spacing for safer keyword checks."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _unique_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        key = _norm(item)
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def infer_retrieval_enrichment_terms(diagnosis: str) -> Dict[str, List[str]]:
    """
    Add search terms that help retrieve the correct guideline rows.

    Important:
    - These are retrieval keywords only.
    - Do NOT use these terms as treatment decisions.
    - The final clinical decision must still come from retrieved guideline text.
    """

    d = _norm(diagnosis)

    enrichment = {
        "diagnosis_terms": [],
        "severity_terms": [],
        "treatment_terms": [],
        "context_terms": [],
    }

    # Respiratory / CAP
    if any(x in d for x in [
        "community-acquired pneumonia",
        "community acquired pneumonia",
        "cap",
        "pneumonia",
        "lower respiratory tract infection",
        "lrtI".lower(),
    ]):
        enrichment["diagnosis_terms"].extend([
            "clinical criteria",
            "imaging",
            "chest x-ray",
            "CXR",
            "confirmation",
        ])
        enrichment["severity_terms"].extend([
            "CURB-65",
            "CRB-65",
            "confusion",
            "urea",
            "respiratory rate",
            "blood pressure",
            "age",
            "severity assessment",
            "risk stratification",
        ])
        enrichment["treatment_terms"].extend([
            "low severity",
            "moderate severity",
            "high severity",
            "outpatient",
            "inpatient",
            "ICU",
            "empirical antibiotic",
            "atypical coverage",
        ])

    # SSTI / cellulitis
    if any(x in d for x in [
        "cellulitis",
        "skin and soft tissue",
        "ssti",
        "soft tissue infection",
        "wound infection",
        "abscess",
    ]):
        enrichment["diagnosis_terms"].extend([
            "cellulitis",
            "skin and soft tissue infection",
            "clinical features",
        ])
        enrichment["severity_terms"].extend([
            "mild",
            "moderate",
            "severe",
            "generalised",
            "systemic signs",
            "purulent",
            "non-purulent",
        ])
        enrichment["treatment_terms"].extend([
            "mild cellulitis",
            "moderate cellulitis",
            "severe cellulitis",
            "oral antibiotic",
            "IV antibiotic",
            "empirical treatment",
            "alternative",
        ])
        enrichment["context_terms"].extend([
            "diabetic foot",
            "bite wound",
            "contaminated wound",
            "necrotising infection",
            "anaerobic",
            "polymicrobial",
        ])

    # Urology / UTI / pyelonephritis
    if any(x in d for x in [
        "pyelonephritis",
        "urosepsis",
        "urinary tract infection",
        "uti",
        "complicated uti",
        "cystitis",
    ]):
        enrichment["diagnosis_terms"].extend([
            "urinary symptoms",
            "urine culture",
            "blood culture",
            "diagnosis",
        ])
        enrichment["severity_terms"].extend([
            "complicated",
            "uncomplicated",
            "urosepsis",
            "sepsis",
            "inpatient",
            "outpatient",
            "severity",
        ])
        enrichment["treatment_terms"].extend([
            "pyelonephritis",
            "urosepsis",
            "complicated UTI",
            "empirical antibiotic",
            "oral antibiotic",
            "IV antibiotic",
        ])

    # CNS infections
    if any(x in d for x in [
        "meningitis",
        "encephalitis",
        "central nervous system",
        "cns infection",
    ]):
        enrichment["diagnosis_terms"].extend([
            "lumbar puncture",
            "CSF",
            "blood culture",
            "diagnosis",
        ])
        enrichment["severity_terms"].extend([
            "severe",
            "altered mental status",
            "seizure",
            "empirical",
        ])
        enrichment["treatment_terms"].extend([
            "empirical treatment",
            "meningitis treatment",
            "encephalitis treatment",
            "IV antibiotic",
            "antiviral",
        ])

    # GI / intra-abdominal
    if any(x in d for x in [
        "gastrointestinal",
        "gi infection",
        "intra-abdominal",
        "cholangitis",
        "cholecystitis",
        "diverticulitis",
        "peritonitis",
        "appendicitis",
        "diarrhoea",
        "gastroenteritis",
    ]):
        enrichment["diagnosis_terms"].extend([
            "diagnosis",
            "culture",
            "imaging",
            "source control",
        ])
        enrichment["severity_terms"].extend([
            "mild",
            "moderate",
            "severe",
            "sepsis",
            "complicated",
            "uncomplicated",
        ])
        enrichment["treatment_terms"].extend([
            "empirical antibiotic",
            "anaerobic coverage",
            "gram negative coverage",
            "oral antibiotic",
            "IV antibiotic",
        ])
        enrichment["context_terms"].extend([
            "anaerobic",
            "polymicrobial",
            "source control",
        ])

    # ENT / eye / dental-style infections
    if any(x in d for x in [
        "sinusitis",
        "otitis",
        "tonsillitis",
        "pharyngitis",
        "ear nose throat",
        "ent",
        "ophthalmology",
        "eye infection",
        "conjunctivitis",
        "orbital cellulitis",
    ]):
        enrichment["diagnosis_terms"].extend([
            "diagnosis",
            "clinical features",
        ])
        enrichment["severity_terms"].extend([
            "mild",
            "moderate",
            "severe",
            "complicated",
        ])
        enrichment["treatment_terms"].extend([
            "empirical treatment",
            "oral antibiotic",
            "IV antibiotic",
            "alternative",
        ])

    # Bone/joint
    if any(x in d for x in [
        "osteomyelitis",
        "septic arthritis",
        "bone infection",
        "joint infection",
    ]):
        enrichment["diagnosis_terms"].extend([
            "diagnosis",
            "culture",
            "imaging",
            "blood culture",
        ])
        enrichment["severity_terms"].extend([
            "acute",
            "chronic",
            "severe",
            "complicated",
        ])
        enrichment["treatment_terms"].extend([
            "empirical antibiotic",
            "targeted therapy",
            "IV antibiotic",
            "duration",
        ])

    # Febrile neutropenia
    if any(x in d for x in [
        "febrile neutropenia",
        "neutropenic fever",
        "neutropenia",
    ]):
        enrichment["diagnosis_terms"].extend([
            "fever",
            "absolute neutrophil count",
            "ANC",
            "blood culture",
        ])
        enrichment["severity_terms"].extend([
            "high risk",
            "low risk",
            "sepsis",
            "inpatient",
        ])
        enrichment["treatment_terms"].extend([
            "empirical antibiotic",
            "anti-pseudomonal",
            "IV antibiotic",
        ])

    # Always useful across antimicrobial guidelines
    enrichment["diagnosis_terms"].extend([
        "diagnosis",
        "criteria",
        "clinical criteria",
    ])
    enrichment["severity_terms"].extend([
        "severity",
        "assessment",
        "risk",
        "mild",
        "moderate",
        "severe",
    ])
    enrichment["treatment_terms"].extend([
        "treatment",
        "empirical",
        "antibiotic",
        "dose",
        "route",
        "frequency",
        "duration",
        "alternative",
    ])

    for key in enrichment:
        enrichment[key] = _unique_keep_order(enrichment[key])

    return enrichment


def build_structured_retrieval_queries(
    diagnosis: str,
    antimicrobial_names: List[str],
    patient: Dict[str, Any] | None = None,
    labs: Dict[str, Any] | None = None,
    vitals: Dict[str, Any] | None = None,
) -> List[Dict[str, str]]:
    """
    Build broad but clinically structured retrieval queries.

    Purpose:
    - Help RAG retrieve diagnosis criteria, severity criteria, and treatment rows.
    - Avoid relying only on diagnosis + drug names.
    - Do not make final clinical decisions here.

    Returns:
    [
        {"label": "...", "query": "..."},
        ...
    ]
    """

    patient = patient or {}
    labs = labs or {}
    vitals = vitals or {}

    diagnosis_clean = (diagnosis or "").strip()
    antimicrobial_names = [
        str(x).strip().lower()
        for x in antimicrobial_names
        if str(x).strip()
    ]
    antimicrobial_names = _unique_keep_order(antimicrobial_names)

    drug_terms = " ".join(antimicrobial_names)

    enrichment = infer_retrieval_enrichment_terms(diagnosis_clean)

    diagnosis_terms = " ".join(enrichment["diagnosis_terms"])
    severity_terms = " ".join(enrichment["severity_terms"])
    treatment_terms = " ".join(enrichment["treatment_terms"])
    context_terms = " ".join(enrichment["context_terms"])

    # Patient-data keywords are for retrieval only, not decision-making.
    patient_terms = []

    allergy_text = " ".join(
        str(patient.get(k, ""))
        for k in ["allergy", "allergy_details", "Allergy Details"]
    ).strip()
    if allergy_text:
        patient_terms.append(f"allergy hypersensitivity {allergy_text}")

    egfr = (
        labs.get("eGFR")
        or labs.get("egfr")
        or labs.get("renal_function")
        or patient.get("renal_function")
    )
    if egfr:
        patient_terms.append(f"renal dose adjustment eGFR {egfr}")

    if vitals.get("SpO2") or vitals.get("spo2"):
        patient_terms.append("oxygen saturation hypoxia severity")

    if vitals.get("temperature") or vitals.get("temp"):
        patient_terms.append("fever clinical criteria")

    if labs.get("WBC") or labs.get("wbc"):
        patient_terms.append("white blood cell WBC clinical criteria")

    patient_terms = " ".join(patient_terms)

    queries = [
        {
            "label": "diagnosis_criteria",
            "query": (
                f"{diagnosis_clean} {diagnosis_terms} "
                f"confirmation investigation imaging culture"
            ),
        },
        {
            "label": "severity_assessment",
            "query": (
                f"{diagnosis_clean} {severity_terms} "
                f"severity score severity assessment risk stratification"
            ),
        },
        {
            "label": "low_mild_treatment",
            "query": (
                f"{diagnosis_clean} low mild outpatient uncomplicated "
                f"{treatment_terms} {drug_terms}"
            ),
        },
        {
            "label": "moderate_inpatient_treatment",
            "query": (
                f"{diagnosis_clean} moderate inpatient generalised "
                f"{treatment_terms} {drug_terms}"
            ),
        },
        {
            "label": "high_severe_treatment",
            "query": (
                f"{diagnosis_clean} high severe ICU sepsis complicated "
                f"{treatment_terms} {drug_terms}"
            ),
        },
        {
            "label": "drug_dose_route_frequency",
            "query": (
                f"{diagnosis_clean} {drug_terms} dose route frequency "
                f"mg oral PO IV q6H q8H q12H q24H duration"
            ),
        },
        {
            "label": "alternative_allergy_options",
            "query": (
                f"{diagnosis_clean} {drug_terms} alternative allergy "
                f"penicillin cephalosporin beta-lactam hypersensitivity"
            ),
        },
        {
            "label": "renal_adjustment",
            "query": (
                f"{drug_terms} renal dose adjustment eGFR creatinine clearance "
                f"renal impairment normal renal function"
            ),
        },
        {
            "label": "special_context",
            "query": (
                f"{diagnosis_clean} {context_terms} anaerobic polymicrobial "
                f"bite wound contaminated wound diabetic foot necrotising abscess"
            ),
        },
        {
            "label": "full_regimen_check",
            "query": (
                f"{diagnosis_clean} {drug_terms} antimicrobial regimen "
                f"combination therapy monotherapy duplicate therapy indication "
                f"{patient_terms}"
            ),
        },
    ]

    # Clean spacing and remove duplicate query strings
    final_queries = []
    seen = set()

    for q in queries:
        cleaned_query = re.sub(r"\s+", " ", q["query"]).strip()
        key = cleaned_query.lower()

        if cleaned_query and key not in seen:
            seen.add(key)
            final_queries.append({
                "label": q["label"],
                "query": cleaned_query,
            })

    return final_queries

def retrieve_structured_chunks(
    store,
    diagnosis: str,
    antimicrobial_names: List[str],
    allowed_sources=None,
    patient: Dict[str, Any] | None = None,
    labs: Dict[str, Any] | None = None,
    vitals: Dict[str, Any] | None = None,
    per_query_k: int = 4,
    final_k: int = 14,
):
    """
    Retrieve guideline chunks using structured query buckets.

    This function does not require metadata indexing.
    It searches multiple targeted queries, labels each chunk,
    deduplicates, then reranks the combined pool.
    """

    allowed_sources = allowed_sources or []

    retrieval_queries = build_structured_retrieval_queries(
        diagnosis=diagnosis,
        antimicrobial_names=antimicrobial_names,
        patient=patient,
        labs=labs,
        vitals=vitals,
    )

    all_items = []

    print("\n" + "=" * 60)
    print("DEBUG: Structured retrieval queries")
    print("=" * 60)

    for q in retrieval_queries:
        label = q["label"]
        query = q["query"]

        try:
            raw_results = store.search(query, per_query_k)
        except Exception as e:
            print(f"[WARN] Retrieval failed for bucket={label}: {e}")
            raw_results = []

        if allowed_sources:
            filtered = [
                item for item in raw_results
                if item.get("meta", {}).get("source") in allowed_sources
            ]
            results = filtered if filtered else raw_results
        else:
            results = raw_results

        print(f"Bucket: {label}")
        print(f"Query : {query}")
        print(f"Hits  : {len(results)}")

        for item in results:
            item = dict(item)
            item["retrieval_bucket"] = label
            item["retrieval_query"] = query
            all_items.append(item)

    # Deduplicate.
    # Prefer metadata source/page if available; otherwise use first 700 chars of text.
    seen = set()
    deduped = []

    for item in all_items:
        text = item.get("text", "") or ""
        meta = item.get("meta", {}) or {}

        file_path = meta.get("file_path", "")
        page = meta.get("page", "")
        source = meta.get("source", "")

        if file_path or page or source:
            key = (source, file_path, page, text[:200])
        else:
            key = text[:700].lower()

        if key in seen:
            continue

        seen.add(key)
        deduped.append(item)

    print(f"DEBUG: Structured retrieval raw chunks: {len(all_items)}")
    print(f"DEBUG: Structured retrieval deduped chunks: {len(deduped)}")

    # Rerank combined pool.
    # Your reranker currently filters by min_score=0.4 by default, which can sometimes drop
    # useful guideline rows. For this structured retrieval, consider min_score=0.25–0.35.
    rerank_query = (
        f"{diagnosis} {' '.join(antimicrobial_names)} "
        f"diagnosis severity treatment regimen dose route frequency "
        f"allergy renal adjustment"
    )

    try:
        retrieved = hybrid_rerank(
            rerank_query,
            deduped,
            top_k=final_k,
            min_score=0.25,
        )
    except TypeError:
        # Fallback if your hybrid_rerank signature does not accept min_score.
        retrieved = hybrid_rerank(
            rerank_query,
            deduped,
            top_k=final_k,
        )
    except Exception as e:
        print(f"[WARN] Reranking failed, using deduped results directly: {e}")
        retrieved = deduped[:final_k]

    print(f"DEBUG: Structured retrieval final chunks: {len(retrieved)}")
    print("=" * 60 + "\n")

    return retrieved

@app.route("/ask", methods=["POST", "OPTIONS"])

def ask():
    """
    Main RAG endpoint with full pre-processing pipeline.
    Flow:
      1. Parse input
      2. Pre-process medicines (spell check, brand resolution, class tagging)
      3. Run safety checks (duplication, max dose)
      4. Retrieve guideline chunks
      5. Build prompt with all pre-computed verdicts
      6. Call LLM
      7. Post-process and return
    """
    if request.method == "OPTIONS":
        resp = make_response("", 200)
        req_headers = request.headers.get("Access-Control-Request-Headers", "")
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = (
            req_headers if req_headers else "Content-Type, Authorization"
        )
        return resp

    t0 = time.time()
    try:
    
        data = request.get_json(force=True, silent=True) or {}
    
        # Debug logging
        with open('received_data.json', 'w') as json_file:
            json.dump(data, json_file, indent=2)
    
        print("\n" + "="*60)
        print("DEBUG: Received data from Flutter")
        print("="*60)
        print(json.dumps(data, indent=2))
    
        question = (data.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Missing 'question'"}), 400
    
        k = int(data.get("k", TOP_K))
        age_raw = data.get("age", None)
        try:
            age = int(age_raw) if age_raw else None
        except (ValueError, TypeError):
            age = None
    
        patient_data = dict(data.get("patient", {}) or {})
        labs_data = data.get("labs", {})
        vitals_data = data.get("vitals", {})
        diagnosis = (data.get("diagnosis") or "").strip()
        medicines_raw = data.get("prescribed_medicines", [])
    
        allergy_val = (
            patient_data.get("allergy_details") or
            patient_data.get("allergy") or
            patient_data.get("Allergy Details") or
            data.get("allergy_details") or
            data.get("allergy") or
            data.get("Allergy Details") or
            (vitals_data.get("allergy_details") if isinstance(vitals_data, dict) else None) or
            (vitals_data.get("allergy") if isinstance(vitals_data, dict) else None) or
            (vitals_data.get("Allergy Details") if isinstance(vitals_data, dict) else None)
        )
        if allergy_val and not (
            patient_data.get("allergy_details") or
            patient_data.get("allergy") or
            patient_data.get("Allergy Details")
        ):
            patient_data["allergy_details"] = allergy_val
    
        if age and age < 18:
            print("[WARN] Paediatric patient — only adult guidelines available")
    
        allowed = ALLOWED_SOURCES
    
        # =========================================================
        # PHASE 1: PRE-PROCESSING LAYER
        # Spell check, brand-to-generic, class tagging
        # =========================================================
        medicines = []
        preprocessing_alerts = []
    
        for med in medicines_raw:
            if not med:
                continue
    
            original_name = med.get("name", "").strip()
            if not original_name:
                continue
    
            # Resolve drug name (spell check + brand-to-generic)
            generic_name, original, was_corrected = resolve_drug_name(original_name)
    
            if was_corrected:
                print(f"DEBUG: Drug name corrected: '{original_name}' → '{generic_name}'")
                preprocessing_alerts.append({
                    "type": "SPELL_CORRECTION",
                    "severity": "INFO",
                    "message": (
                        f"Drug name '{original_name}' was auto-corrected to "
                        f"'{generic_name}'. Please verify this is correct."
                    )
                })
    
            prn_val = med.get("prn", med.get("PRN", False))
            if isinstance(prn_val, str):
                prn_val = prn_val.strip().lower() in ("true", "1", "yes", "y", "checked", "on")
    
            # Build enriched medicine dict
            enriched = {
                "name": generic_name,
                "generic_name": generic_name,
                "original_name": original_name,
                "was_corrected": was_corrected,
                "dose": med.get("dose", ""),
                "unit": med.get("unit", "mg"),
                "frequency": med.get("frequency", ""),
                "route": med.get("route", ""),
                "prn": bool(prn_val),
                "drug_class": get_drug_class(generic_name),
            }
            medicines.append(enriched)
    
        print(f"\nDEBUG: Processed {len(medicines)} medicines:")
        for m in medicines:
            print(f"  {m['original_name']} → {m['generic_name']} [{m['drug_class']}]"
                  f" (corrected={m['was_corrected']})")
    
        # =========================================================
        # PHASE 2: DETERMINISTIC SAFETY CHECKS
        # Duplication, max dose limits
        # =========================================================
    
        # Check ingredient duplication (CRITICAL — same active ingredient)
        duplication_alerts = check_ingredient_duplication(medicines)
        preprocessing_alerts.extend(duplication_alerts)
        if duplication_alerts:
            print(f"DEBUG: DUPLICATION DETECTED: {duplication_alerts}")
    
        # Check same-class redundancy (WARNING — same antibiotic class)
        class_alerts = check_class_overlap(medicines)
        preprocessing_alerts.extend(class_alerts)
        if class_alerts:
            print(f"DEBUG: CLASS OVERLAP DETECTED: {class_alerts}")
    
        # Check max dose safety for each drug
        for med in medicines:
            dose_str = med.get("dose", "")
            unit = med.get("unit", "mg")
            frequency = med.get("frequency", "")
    
            try:
                dose_val = float(dose_str)
                if unit.lower() == 'g':
                    dose_val = dose_val * 1000
            except (ValueError, TypeError):
                continue
    
            freq_hours = normalize_frequency_to_hours(frequency) if frequency else None
            dose_alert = check_max_dose_safety(med["generic_name"], dose_val, freq_hours)
            if dose_alert:
                preprocessing_alerts.append(dose_alert)
                print(f"DEBUG: DOSE SAFETY ALERT: {dose_alert['message']}")
    
        if preprocessing_alerts:
            print(f"\nDEBUG: Total preprocessing alerts: {len(preprocessing_alerts)}")
            for alert in preprocessing_alerts:
                print(f"  [{alert['severity']}] {alert['message']}")
    
        # =========================================================
        # PHASE 3: RETRIEVAL
        # Separate antimicrobial retrieval from anticoagulant drugs
        # =========================================================
        # Only use antimicrobial drug names in rerank query
        antimicrobial_names = [
            m["generic_name"] for m in medicines
            if m["drug_class"] == DrugClass.ANTIBIOTIC
        ]
        non_antimicrobial_names = [
            m["generic_name"] for m in medicines
            if m["drug_class"] != DrugClass.ANTIBIOTIC
        ]
    
        if non_antimicrobial_names:
            print(f"DEBUG: Non-antimicrobial drugs excluded from rerank: {non_antimicrobial_names}")
    
        retrieved = retrieve_structured_chunks(
        store=STORE,
        diagnosis=diagnosis,
        antimicrobial_names=antimicrobial_names,
        allowed_sources=allowed,
        patient=patient_data,
        labs=labs_data,
        vitals=vitals_data,
        per_query_k=4,
        final_k=max(k, 14),
    )
        

        print(f"DEBUG: Retrieved {len(retrieved)} documents for diagnosis")

        # =========================================================
        # PHASE 3b: PER-DRUG REVERSE LOOKUP
        # For each antibiotic, search guidelines BY DRUG NAME to find
        # what diseases/conditions that drug is actually indicated for.
        # This enables the system to say "Daptomycin is indicated for
        # MRSA bacteremia and skin infections, NOT for pneumonia."
        # =========================================================
        per_drug_results = {}
        for med in medicines:
            drug_name = med["generic_name"]
            drug_class = med.get("drug_class", get_drug_class(drug_name))

            # Check if drug appears in the diagnosis-specific retrieved chunks
            found_in_diagnosis_chunks = any(
                drug_name.lower() in item["text"].lower()
                for item in retrieved
            )

            # --- Reverse lookup: search guidelines for the DRUG NAME ---
            # This finds which diseases/chapters mention this drug
            drug_query = f"{drug_name}"
            drug_results_raw = STORE.search(drug_query, k=10)
            drug_results = [
                item for item in drug_results_raw
                if item.get("meta", {}).get("source") in allowed
            ]

            # Extract the disease/chapter context from chunks where drug IS mentioned
            indicated_contexts = []
            indicated_chunks = []
            for item in drug_results:
                if drug_name.lower() in item["text"].lower():
                    meta = item.get("meta", {})
                    file_path = meta.get("file_path", "")
                    source_label = meta.get("source", "")
                    page = meta.get("page", "")

                    # Extract chapter/disease from filename
                    import os
                    basename = os.path.basename(file_path) if file_path else ""
                    # Clean up filename to get chapter name
                    chapter_name = basename
                    for ext in ('.pdf', '.PDF', '.txt', '.docx'):
                        if chapter_name.endswith(ext):
                            chapter_name = chapter_name[:-len(ext)]

                    context_entry = {
                        "chapter": chapter_name,
                        "source": source_label,
                        "page": page,
                        "snippet": item["text"][:300],
                    }

                    # Avoid duplicate chapters
                    if chapter_name not in [c["chapter"] for c in indicated_contexts]:
                        indicated_contexts.append(context_entry)
                    indicated_chunks.append(item)

            # Check if any of the indicated chapters match the current diagnosis
            # (i.e., the drug IS in the guidelines but for a DIFFERENT disease)
            diagnosis_lower = diagnosis.lower()
            matches_current_diagnosis = found_in_diagnosis_chunks

            per_drug_results[drug_name] = {
                "found_in_diagnosis_chunks": found_in_diagnosis_chunks,
                "matches_current_diagnosis": matches_current_diagnosis,
                "indicated_contexts": indicated_contexts,
                "indicated_chunks": indicated_chunks,
                "results": drug_results,
            }

            print(f"DEBUG: Drug '{drug_name}' — "
                  f"in_diagnosis_chunks={found_in_diagnosis_chunks}, "
                  f"indicated_chapters={[c['chapter'] for c in indicated_contexts]}")

        # =========================================================
        # PHASE 4: BUILD PROMPT & CALL LLM
        # =========================================================
        prompt = make_prompt(
            question=question,
            retrieved=retrieved,
            patient=patient_data,
            labs=labs_data,
            vitals=vitals_data,
            diagnosis=diagnosis,
            medicines=medicines,
            per_drug_results=per_drug_results,
            preprocessing_alerts=preprocessing_alerts
        )

        print(f"DEBUG: Prompt length: {len(prompt)} chars")

        answer = call_ollama(prompt)

        print(f"\nDEBUG: Raw LLM response (length {len(answer)} chars):")
        print(f"'{answer[:500]}'...")
        print("="*60)

        answer = ensure_verification_line(answer)

        # Replace LLM-generated placeholder references with real guideline citations
        answer = fix_references(answer, retrieved)

        elapsed = round(time.time() - t0, 3)

        return jsonify({
            "question": question,
            "answer": answer,
            "retrieved": retrieved,
            "preprocessing_alerts": preprocessing_alerts,
            "elapsed_s": elapsed
        })

    except Exception as e:
        elapsed = round(time.time() - t0, 3)
        print(f"DEBUG: ERROR - {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": f"Backend failed: {e}",
            "elapsed_s": elapsed
        }), 500


# =========================
# Main entry point
# =========================
if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
