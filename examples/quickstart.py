"""Three decisions in one call.

    pip install torch transformers peft accelerate bitsandbytes
    python examples/quickstart.py

The base weights (31B, 4-bit) and the two adapters are downloaded from the Hub on first use; one 24 GB GPU is enough.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yuris_decision import YurisDecision  # noqa: E402

model = YurisDecision("onyul-ai/YURIS-Decision")

english = ("Invoice INV-1042: total 1,200 USD, vendor 'North Supplies', approved by e-mail on 2026-12-03. "
           "The purchase order PO-77 has not been received.")
questions = [
    {"type": "choice", "instructions": "Which action fits the state?",
     "criteria": {"pay": "Pay the invoice now", "hold": "Hold it until the purchase order arrives",
                  "reject": "Reject the invoice"}},
    {"type": "noul", "instructions": "The invoice needs human review."},
    {"type": "score", "instructions": "How urgent is this invoice?", "criteria": ["low", "medium", "high"]},
]
def show(q, p) -> None:
    text = ", ".join(f"{k}: {v:.3f}" for k, v in p.items())
    print(f"{q['type']:6s} {{ {text} }}")


for q, p in zip(questions, model.decide(english, questions)):
    show(q, p)

# A prompt that contains Hangul is read by the Korean specialist adapter.
korean = "세금계산서 INV-1042: 합계 1,200달러, 공급업체 '북부물산', 2026-12-03 에 메일로 승인됨. 발주서 PO-77 은 아직 접수되지 않음."
questions_ko = [{"type": "choice", "instructions": "어떤 조치가 맞은가?",
                 "criteria": {"pay": "지금 지급한다", "hold": "발주서가 도착할 때까지 보류한다"}}]
for q, p in zip(questions_ko, model.decide(korean, questions_ko)):
    show(q, p)
