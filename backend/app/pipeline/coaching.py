import json
from typing import Any, Dict, List
from app.config import GEMINI_API_KEY, GEMINI_MODEL, LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL

GENERIC_CONTROL_ADVICE = {
    "mode": "generic_control",
    "provider": "structured_generic_guide",
    "goal": "Deliver a clear, well-paced, audience-focused presentation with steady eye contact and organized key points.",
    "reality": "You are in the Generic-Feedback Control group (Group 2). To evaluate whether personalized multimodal AI feedback outperforms general advice, individualized scores and SHAP diagnostics are hidden during the trial.",
    "options": [
        "Structure your talk into a clear 3-part outline: opening hook, 2–3 core points with examples, and a crisp closing summary.",
        "Pause briefly for 1 second after key ideas instead of rushing through transitions.",
        "Look directly at the camera lens during main points to maintain steady audience connection.",
        "Vary your vocal tone and facial expressions naturally to emphasize important ideas.",
    ],
    "will": "Rehearse your presentation twice this week, timing yourself and focusing on clear openings, deliberate pauses, and steady camera focus.",
}

WAITLIST_RESPONSE = {
    "mode": "waitlist",
    "provider": "waitlist_control",
    "goal": "Recording received for the Waitlist Control group (Group 3).",
    "reality": "No automated scores or coaching feedback are displayed during the 30-day waitlist period. Your recording has been securely logged for baseline/post-test evaluation.",
    "options": [
        "Continue your normal preparation routine without automated coaching.",
        "Full SPEAKSMART feedback will be unlocked after the 30-day pilot period concludes.",
    ],
    "will": "Return for your scheduled post-test recording on both your practiced and unfamiliar topics.",
}


def _build_offline_grow(
    topic_title: str,
    scores: Dict[str, float],
    shap_explanations: Dict[str, List[Dict[str, Any]]],
    topic_mismatch: bool = False,
) -> Dict[str, Any]:
    analytic = {k: v for k, v in scores.items() if k != "Overall Rating"}
    sorted_dims = sorted(analytic.items(), key=lambda kv: kv[1])
    weakest_dim, weakest_val = sorted_dims[0]
    second_dim, second_val = sorted_dims[1]
    strongest_dim, strongest_val = sorted_dims[-1]

    weak_drivers = shap_explanations.get(weakest_dim, [])
    neg_labels = [d["label"] for d in weak_drivers if d["direction"] == "negative"][:2]
    if not neg_labels and weak_drivers:
        neg_labels = [d["label"] for d in weak_drivers[:2]]
    driver_str = ", ".join(neg_labels) if neg_labels else "delivery consistency cues"

    action_bank = {
        "Eye Contact": [
            "Place a small sticky note next to your webcam lens as a visual anchor so your gaze stays centered.",
            "Keep speaker notes directly beneath the camera in 3–4 short bullet points instead of reading full paragraphs.",
            "Hold steady camera focus for 3–4 seconds at the end of every key sentence.",
        ],
        "Voice & Talk": [
            "Slow down by 10–15% on technical terms and insert a clean 1-second pause after each major point.",
            "Practice emphasizing 2 key words per sentence with slightly higher pitch and volume.",
            "Record a 45-second warm-up focusing on steady breathing to reduce vocal flatness or rushing.",
        ],
        "Clarity": [
            "Signpost transitions explicitly (e.g., 'First...', 'Next...', 'In summary...') so listeners follow easily.",
            "Break long multi-clause sentences into shorter, punchier statements.",
            "Define technical terms in plain English right after introducing them.",
        ],
        "Nonverbal Expressiveness": [
            "Maintain natural head nods and subtle eyebrow lift when introducing key insights.",
            "Keep your upper torso framed comfortably so natural posture and facial expressions stay visible.",
            "Match your facial warmth to your opening and closing remarks.",
        ],
        "Content": [
            "Back each core claim with one concrete example, metric, or real-world use case.",
            "Trim tangential details and keep every 30-second block tied to one takeaway.",
            "End with a clear 2-sentence takeaway summarizing the main evidence.",
        ],
        "Topic": [
            "Open with a 15-second hook explaining why the topic matters to the audience.",
            "Connect each section back to the central problem statement.",
            "Preview your outline in the first 20 seconds so the audience knows what to expect.",
        ],
    }

    options = action_bank.get(weakest_dim, action_bank["Clarity"])
    target_val = min(5.0, round(weakest_val + 0.5, 1))
    mismatch_note = (
        f" Notably, your spoken remarks did not closely match your entered topic ('{topic_title}'); "
        "aligning your opening and key examples directly to the stated topic will immediately strengthen clarity and relevance."
        if topic_mismatch
        else ""
    )

    return {
        "mode": "full_speaksmart",
        "provider": "explainable_ai_coach",
        "goal": (
            f"Raise your {weakest_dim} score from {weakest_val:.2f} to {target_val:.1f}/5.0 "
            f"(and strengthen {second_dim} at {second_val:.2f}/5.0) while preserving your strength in {strongest_dim} ({strongest_val:.2f}/5.0)."
        ),
        "reality": (
            f"For '{topic_title}', your Overall Rating is {scores.get('Overall Rating', 0):.2f}/5.0. "
            f"Your {weakest_dim} ({weakest_val:.2f}) was most strongly influenced by {driver_str}, "
            f"while your strongest area was {strongest_dim} ({strongest_val:.2f}).{mismatch_note}"
        ),
        "options": options,
        "will": (
            f"Before your next practice recording, rehearse a 90-second segment targeting {weakest_dim}, "
            f"apply the first two techniques above, and re-record to track your progress."
        ),
    }


def _build_llm_prompt(
    topic_title: str,
    scores: Dict[str, float],
    shap_explanations: Dict[str, List[Dict[str, Any]]],
    topic_mismatch: bool = False,
) -> str:
    compact_cues = {
        dim: [
            {"cue": d["label"], "effect": "helped" if d["direction"] == "positive" else "held back"}
            for d in drivers[:3]
        ]
        for dim, drivers in shap_explanations.items()
    }
    mismatch_instruction = (
        "- IMPORTANT: The speaker's spoken presentation did NOT match the entered topic. "
        "Explicitly note this topic mismatch in 'reality' and advise aligning the talk with the stated topic.\n"
        if topic_mismatch
        else ""
    )
    return f"""You are SPEAKSMART, a warm, encouraging presentation coach using the GROW framework.
Presentation Topic: {topic_title}
Topic Mismatch Detected: {"Yes" if topic_mismatch else "No"}
Scores (1.0 to 5.0): {json.dumps(scores)}
Key Delivery Cues: {json.dumps(compact_cues)}

Rules:
- Base your coaching ONLY on the supplied scores and plain-English delivery cues. Do not invent observations.
- Write in warm, encouraging, actionable plain English for a student presenter.
- NEVER mention "TreeSHAP", "SHAP", raw decimal attribution numbers (such as -0.0922 or 0.0364), or internal variable names.
{mismatch_instruction}- Return ONLY valid JSON with exact keys: "goal" (string), "reality" (string), "options" (array of 3 concise strings), "will" (string).
"""


def _parse_grow_json(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
    data = json.loads(cleaned.strip())
    if not all(k in data for k in ("goal", "reality", "options", "will")):
        raise ValueError("Missing required GROW keys in LLM response.")
    if not isinstance(data["options"], list) or len(data["options"]) == 0:
        raise ValueError("'options' must be a non-empty list in LLM response.")
    data["options"] = [str(opt).strip() for opt in data["options"][:3]]
    return data


def generate_coaching(
    study_group: str,
    topic_title: str,
    scores: Dict[str, float],
    shap_explanations: Dict[str, List[Dict[str, Any]]],
    topic_mismatch: bool = False,
) -> Dict[str, Any]:
    # Enforce randomized trial group masking
    if study_group == "generic_control":
        return GENERIC_CONTROL_ADVICE
    if study_group == "waitlist":
        return WAITLIST_RESPONSE

    prompt = _build_llm_prompt(topic_title, scores, shap_explanations, topic_mismatch=topic_mismatch)

    if LLM_PROVIDER == "gemini":
        if not GEMINI_API_KEY:
            print(
                "[SPEAKSMART WARNING] LLM_PROVIDER='gemini' is configured, but GEMINI_API_KEY is missing. "
                "Falling back to offline GROW coaching."
            )
        else:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=GEMINI_API_KEY)
                model_name = GEMINI_MODEL or "gemini-3.5-flash-lite"
                if model_name == "gemini-2.5-flash":
                    model_name = "gemini-3.5-flash-lite"
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                parsed = _parse_grow_json(resp.text or "")
                return {
                    "mode": "full_speaksmart",
                    "provider": f"gemini ({model_name})",
                    **parsed,
                }
            except Exception as exc:
                print(
                    f"[SPEAKSMART WARNING] Gemini API call failed ({type(exc).__name__}: {exc}). "
                    "Falling back to offline GROW coaching."
                )

    if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.responses.create(model=OPENAI_MODEL, input=prompt)
            parsed = _parse_grow_json(resp.output_text or "")
            return {
                "mode": "full_speaksmart",
                "provider": f"openai ({OPENAI_MODEL})",
                **parsed,
            }
        except Exception:
            pass

    return _build_offline_grow(topic_title, scores, shap_explanations, topic_mismatch=topic_mismatch)
