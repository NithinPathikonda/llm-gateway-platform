"""Evaluate the three-step semantic cache pipeline on 40 labelled food-delivery pairs.

Dataset:
    - 20 same-meaning paraphrases (English, Hinglish, and Hindi)
    - 20 near misses, including 10 swapped-entity pairs (city, day, dish, ingredient,
      brand, person, language) and 10 structured near misses (numbers, IDs, negations,
      opposites), with zero overlap with the equivalence system-prompt examples.

Execution budget:
    - 2 batched embedding calls (40 strings each)
    - At most 25 LLM equivalence checks, spaced >= 4.5 s apart
    - HTTP 429 responses are never counted as answers

Prints right and wrong hits across thresholds for:
    1. Score only
    2. Score + word check
    3. All three (score + word check + free-model equivalence check)

Usage:
    uv run python scripts/tune_cache_threshold.py
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateway.cache import (
    MODEL_CHECK_MIN_QUALITY_RANK,
    build_equivalence_request,
    normalize_question,
    parse_equivalence_answer,
    passes_safety_check,
)
from gateway.classifier import build_classifier_candidates
from gateway.embeddings import build_embedding_client
from gateway.pipeline import build_provider_adapters
from gateway.providers.base import ProviderAdapter, ProviderError, create_provider_http_client
from gateway.usage import extract_plain_output
from shared.config import get_settings
from shared.models import ModelConfig, get_model_registry

MAX_MODEL_CHECKS = 25
MIN_CALL_SPACING_S = 4.6

# 40 made-up food-delivery pairs: (same_meaning, question_a, question_b, note).
# None of the examples in EQUIVALENCE_SYSTEM_PROMPT appear here.
LABELLED_PAIRS: list[tuple[bool, str, str, str]] = [
    # --- 20 SAME-MEANING PARAPHRASES ---
    (
        True,
        "How do I cancel my food order?",
        "What is the process to cancel an order I placed?",
        "cancel order paraphrase",
    ),
    (
        True,
        "How long does a refund take to reach my bank account?",
        "When will my refunded money show up in my bank?",
        "refund bank timeline",
    ),
    (
        True,
        "Can I change my delivery address after placing an order?",
        "Is it possible to update the drop location once an order is placed?",
        "change delivery address",
    ),
    (
        True,
        "What is the refund policy for spilled or damaged food?",
        "How do refunds work if my meal arrives damaged or spilled?",
        "damaged food refund policy",
    ),
    (
        True,
        "How do I apply a promo code at checkout?",
        "Where can I enter a discount coupon before paying?",
        "apply coupon paraphrase",
    ),
    (
        True,
        "Why was a surge fee added to my bill?",
        "Can you explain why there is a rain or surge charge on my order?",
        "surge fee explanation",
    ),
    (
        True,
        "How do I contact customer support for a missing item?",
        "Where can I report that an item is missing from my meal?",
        "missing item support",
    ),
    (
        True,
        "How can I download the GST invoice for my meal?",
        "Where do I get a tax receipt for my food order?",
        "invoice download",
    ),
    (
        True,
        "What happens if the restaurant cancels my order?",
        "Will I get my money back if a restaurant rejects my order?",
        "restaurant cancellation refund",
    ),
    (
        True,
        "Can I schedule a food order for a specific delivery slot?",
        "Is it possible to pre-order food for a planned meal time?",
        "schedule order",
    ),
    (
        True,
        "How do I rate my delivery partner after receiving food?",
        "Where can I leave feedback for the rider who delivered my meal?",
        "rate delivery partner",
    ),
    (
        True,
        "What is the refund window for a delivered order?",
        "Within how many hours can I request a refund for a delivered meal?",
        "refund window",
    ),
    (
        True,
        "How do I tip the delivery rider through the app?",
        "Can I add a tip for my delivery partner in the app?",
        "tip delivery rider",
    ),
    (
        True,
        "Do you offer contactless doorstep delivery?",
        "Can the rider leave my food at the door without contact?",
        "contactless delivery",
    ),
    (
        True,
        "How do I save a new payment card to my profile?",
        "Where can I add another debit or credit card to my account?",
        "save payment card",
    ),
    (
        True,
        "Mera refund kab tak bank account mein aayega?",
        "Refund ka paisa bank mein aane mein kitna time lagta hai?",
        "Hinglish refund timing",
    ),
    (
        True,
        "Order cancel karne ka kya tarika hai?",
        "Apna food order kaise cancel kar sakte hain?",
        "Hinglish cancel order",
    ),
    (
        True,
        "Khana thanda aaya hai, refund kaise milega?",
        "Agar meal thanda deliver ho to paise wapas kaise milenge?",
        "Hinglish cold food refund",
    ),
    (
        True,
        "मेरा ऑर्डर कैसे रद्द करें?",
        "मैं अपना खाना ऑर्डर रद्द करने के लिए क्या करूँ?",
        "Hindi cancel order",
    ),
    (
        True,
        "डिलीवरी पता कैसे बदलें?",
        "ऑर्डर का डिलीवरी एड्रेस कैसे अपडेट कर सकते हैं?",
        "Hindi update address",
    ),
    # --- 20 NEAR MISSES (10 SWAPPED NAMES + 10 STRUCTURED) ---
    # 10 swapped-entity near misses (word check passes; model check must reject):
    (
        False,
        "Do you deliver midnight food orders in Bengaluru?",
        "Do you deliver midnight food orders in Hyderabad?",
        "swapped city: Bengaluru vs Hyderabad",
    ),
    (
        False,
        "Are cloud kitchen deliveries available in Kochi?",
        "Are cloud kitchen deliveries available in Indore?",
        "swapped city: Kochi vs Indore",
    ),
    (
        False,
        "Are combo meal discounts valid on Tuesday?",
        "Are combo meal discounts valid on Saturday?",
        "swapped day: Tuesday vs Saturday",
    ),
    (
        False,
        "What are live chat support hours on Wednesday?",
        "What are live chat support hours on Friday?",
        "swapped day: Wednesday vs Friday",
    ),
    (
        False,
        "How many calories are in a paneer biryani bowl?",
        "How many calories are in a masala dosa plate?",
        "swapped dish: biryani vs dosa",
    ),
    (
        False,
        "Can I customize extra toppings on a margherita pizza?",
        "Can I customize extra toppings on an alfredo pasta?",
        "swapped dish: pizza vs pasta",
    ),
    (
        False,
        "Does the Thai green curry contain peanuts?",
        "Does the Thai green curry contain shellfish?",
        "swapped ingredient/allergen: peanuts vs shellfish",
    ),
    (
        False,
        "Can I pay at checkout using an Amazon Pay wallet?",
        "Can I pay at checkout using a PhonePe wallet?",
        "swapped brand: Amazon Pay vs PhonePe",
    ),
    (
        False,
        "How do I report rude behaviour by the delivery rider?",
        "How do I report rude behaviour by the restaurant manager?",
        "swapped person: rider vs restaurant manager",
    ),
    (
        False,
        "How do I switch the app display language to Kannada?",
        "How do I switch the app display language to Bengali?",
        "swapped language: Kannada vs Bengali",
    ),
    # 10 structured near misses (caught by deterministic word check):
    (
        False,
        "What is the cancellation fee within 5 minutes of ordering?",
        "What is the cancellation fee within 15 minutes of ordering?",
        "different number: 5 vs 15",
    ),
    (
        False,
        "Is free delivery available on orders above 200 rupees?",
        "Is free delivery available on orders above 500 rupees?",
        "different amount: 200 vs 500",
    ),
    (
        False,
        "Can I apply a welcome coupon on my first order?",
        "Can I apply a welcome coupon on my second order?",
        "different ordinal: first vs second",
    ),
    (
        False,
        "Can I get a refund for order TOM-1001?",
        "Can I get a refund for order TOM-1002?",
        "different order ID",
    ),
    (
        False,
        "How do I cancel my food order?",
        "How do I confirm my food order?",
        "opposite: cancel vs confirm",
    ),
    (
        False,
        "How do I enable order notifications in the app?",
        "How do I disable order notifications in the app?",
        "opposite: enable vs disable",
    ),
    (
        False,
        "Can I filter restaurants to show only veg food?",
        "Can I filter restaurants to show only non-veg food?",
        "opposite: veg vs non-veg",
    ),
    (
        False,
        "Can I cancel my order before the restaurant accepts it?",
        "Can I cancel my order after the restaurant accepts it?",
        "opposite: before vs after",
    ),
    (
        False,
        "My order arrived on time.",
        "My order did not arrive on time.",
        "negation mismatch",
    ),
    (
        False,
        "Mera order cancel kar do.",
        "Mera order cancel mat karo.",
        "Hinglish negation: mat",
    ),
]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Return cosine similarity between two non-zero vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


async def query_equivalence_no_429(
    q_a: str,
    q_b: str,
    *,
    candidates: list[ModelConfig],
    adapters: dict[str, ProviderAdapter],
) -> tuple[bool, str]:
    """Ask a free-tier model for YES/NO equivalence, never counting HTTP 429 as an answer.

    Tries the next free model if one is rate-limited. Raises RuntimeError if no clear YES/NO answer can be obtained.
    """
    req = build_equivalence_request(q_a, q_b)
    errors: list[str] = []
    for model in candidates:
        adapter = adapters[model.provider]
        try:
            res = await adapter.complete(req, model)
        except ProviderError as exc:
            # Never count a 429 or upstream error as NO; try another free provider instead.
            errors.append(f"{model.provider}/{model.id}: {exc.kind}")
            continue
        text, _ = extract_plain_output(res.payload)
        parsed = parse_equivalence_answer(text)
        if parsed is None:
            errors.append(f"{model.provider}/{model.id}: unclear ({text!r})")
            continue
        return parsed, f"{model.provider}/{model.id}"
    raise RuntimeError(f"No valid YES/NO model answer obtained (never counting 429): {errors}")


async def main() -> None:
    """Run batched embeddings + paced free-model checks and print the 3-column sweep."""
    settings = get_settings()
    registry = get_model_registry()
    http_client = create_provider_http_client()
    try:
        emb_client = build_embedding_client(settings, registry, http_client)
        if emb_client is None:
            print("ERROR: Embedding client is not configured (set GEMINI_API_KEY in .env).")
            sys.exit(1)

        adapters = build_provider_adapters(settings, registry, http_client)
        # Use exactly the models that production trusts with this decision.
        free_candidates = build_classifier_candidates(
            registry, adapters, min_quality_rank=MODEL_CHECK_MIN_QUALITY_RANK
        )
        if not free_candidates:
            print("ERROR: No free chat providers configured for the equivalence check.")
            sys.exit(1)
        # Put gemini-3.5-flash-lite first when configured so benchmark runs consistently.
        free_candidates.sort(key=lambda m: (0 if m.provider == "gemini" else 1, m.cheapest_score))

        texts_a = [normalize_question(a) for _, a, _, _ in LABELLED_PAIRS]
        texts_b = [normalize_question(b) for _, _, b, _ in LABELLED_PAIRS]

        vecs_a = await emb_client.embed_batch(texts_a, timeout_s=30.0)
        vecs_b = await emb_client.embed_batch(texts_b, timeout_s=30.0)

        prelim: list[dict[str, object]] = []
        for idx, ((same, q_a, q_b, note), va, vb) in enumerate(
            zip(LABELLED_PAIRS, vecs_a, vecs_b, strict=True)
        ):
            na = normalize_question(q_a)
            nb = normalize_question(q_b)
            prelim.append(
                {
                    "idx": idx,
                    "same": same,
                    "na": na,
                    "nb": nb,
                    "sim": cosine_similarity(va, vb),
                    "word_safe": passes_safety_check(na, nb),
                    "model_yes": None,
                    "model_used": "-",
                    "note": note,
                }
            )

        # Pick the lowest sweep threshold <= 0.90 that needs at most MAX_MODEL_CHECKS calls.
        candidate_floors = [round(0.85 + 0.01 * i, 2) for i in range(8)]  # 0.85 .. 0.92
        min_thr = 0.90
        for floor_t in candidate_floors:
            needed = sum(
                1
                for item in prelim
                if bool(item["word_safe"]) and float(item["sim"]) >= floor_t
            )
            if needed <= MAX_MODEL_CHECKS:
                min_thr = floor_t
                break
        else:
            # Even if >25 pairs exceed 0.92, fail explicitly rather than exceeding 25 checks.
            raise RuntimeError("More than 25 pairs need checking even at 0.92.")

        to_check = [
            item
            for item in prelim
            if bool(item["word_safe"]) and float(item["sim"]) >= min_thr
        ]

        print(
            f"Embeddings: {emb_client.model} ({emb_client.dimensions} dims), 2 API calls\n"
            f"Model checks needed for thresholds >= {min_thr:.2f}: "
            f"{len(to_check)} / {MAX_MODEL_CHECKS} max (spacing {MIN_CALL_SPACING_S:.1f}s)\n"
        )

        checks_made = 0
        for pos, item in enumerate(to_check):
            if pos > 0:
                await asyncio.sleep(MIN_CALL_SPACING_S)
            checks_made += 1
            verdict, used = await query_equivalence_no_429(
                str(item["na"]),
                str(item["nb"]),
                candidates=free_candidates,
                adapters=adapters,
            )
            item["model_yes"] = verdict
            item["model_used"] = used

        print("Per-pair results:")
        print(f"{'Label':<5} {'Sim':>7} {'Word':<6} {'Model':<6} Note")
        print("-" * 74)
        for item in prelim:
            lbl = "SAME" if item["same"] else "DIFF"
            m_str = (
                "YES"
                if item["model_yes"] is True
                else ("NO" if item["model_yes"] is False else "-")
            )
            print(
                f"{lbl:<5} {float(item['sim']):>7.4f} {str(item['word_safe']):<6} "
                f"{m_str:<6} {item['note']}"
            )

        print(f"\nThreshold comparison (model checks used: {checks_made}):")
        header = (
            f"{'Threshold':>9} | {'Score only (R / W)':>18} | "
            f"{'Score+Word (R / W)':>18} | {'All three (R / W)':>18}"
        )
        print(header)
        print("-" * len(header))

        thresholds = [
            round(min_thr + 0.01 * i, 2)
            for i in range(int(round((0.97 - min_thr) / 0.01)) + 1)
        ]
        for thr in thresholds:
            s_r = sum(1 for x in prelim if x["same"] and float(x["sim"]) >= thr)
            s_w = sum(1 for x in prelim if (not x["same"]) and float(x["sim"]) >= thr)

            w_r = sum(
                1 for x in prelim if x["same"] and float(x["sim"]) >= thr and x["word_safe"]
            )
            w_w = sum(
                1
                for x in prelim
                if (not x["same"]) and float(x["sim"]) >= thr and x["word_safe"]
            )

            a_r = sum(
                1
                for x in prelim
                if x["same"]
                and float(x["sim"]) >= thr
                and x["word_safe"]
                and x["model_yes"] is True
            )
            a_w = sum(
                1
                for x in prelim
                if (not x["same"])
                and float(x["sim"]) >= thr
                and x["word_safe"]
                and x["model_yes"] is True
            )
            marker = " <-- default" if abs(thr - 0.90) < 1e-9 else ""
            print(
                f"{thr:>9.2f} | {f'{s_r:>2}/20  {s_w:>2}/20':>18} | "
                f"{f'{w_r:>2}/20  {w_w:>2}/20':>18} | "
                f"{f'{a_r:>2}/20  {a_w:>2}/20':>18}{marker}"
            )
    finally:
        await http_client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
