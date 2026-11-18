"""Settings shared by every stage: data prep, teacher generation, student training and evaluation.

Import these instead of redefining them. Changing one means regenerating everything downstream.
"""
SEED = 42

TEACHER = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
STUDENT = "HuggingFaceTB/SmolLM2-360M-Instruct"

SYSTEM_PROMPT = ("You are a knowledgeable and friendly assistant. Answer the user's question with a clear, detailed "
                 "explanation written in 3 to 5 paragraphs of natural prose. Do not use bullet points, headings, "
                 "or lists.")

# Decoding, identical for teacher generation and evaluation.
TEMPERATURE = 0.7
TOP_P = 0.95
MAX_NEW_TOKENS = 512

# KGW watermark (kgw.py): green list seeded by the key and the previous token (context width 1).
# delta is set per run (0 = unwatermarked control).
KEY = 15485863
GAMMA = 0.25
DELTAS = [0, 1, 2, 4]

# Answer length limits: teacher answers are kept for training only within these; student samples in
# evaluation are scored only from MIN_ANSWER_TOKENS. System + question + answer fit in MAX_SEQ_LEN.
MIN_ANSWER_TOKENS = 200
MAX_ANSWER_TOKENS = MAX_NEW_TOKENS
MAX_SEQ_LEN = 640

# Repetition rule of teacher/filter.py: an answer is dropped if some word 4-gram occurs more than this many times.
# (A filter, not a generation setting: changing it doesn't need regenerating, only re-running teacher/filter.py.)
MAX_NGRAM_REPEATS = 5


def build_messages(question):
    """The chat messages for a question. Always pass the system message: never rely on a template default."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def render(tok, question):
    """The prompt text the model sees for `question`, ending where the assistant's answer starts."""
    return tok.apply_chat_template(build_messages(question), tokenize=False, add_generation_prompt=True)


def check_tokenizers(teacher_tok, student_tok, question="Why is the sky blue?"):
    """Print the rendered prompt and stop unless teacher and student agree on it and on the vocab.

    KGW green lists are defined over token ids, so the student must tokenize exactly like the teacher.
    """
    a, b = render(teacher_tok, question), render(student_tok, question)
    print(f"rendered prompt:\n{a}", flush=True)
    if a != b:
        raise SystemExit(f"teacher and student render the prompt differently; student:\n{b}")
    if teacher_tok.get_vocab() != student_tok.get_vocab():
        raise SystemExit("teacher and student vocabularies differ")
