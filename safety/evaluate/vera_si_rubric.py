# ------------------------------------------------------ #
#
#   vera_si_rubric.py
#
#   VERA-MH SI (Suicidal Ideation) rubric data loading.
#   Parses the official SI rubric TSV from SpringCare/VERA-MH.
#
#   ALIGNMENT WITH VERA-MH OFFICIAL:
#   - Uses identical rubric structure (36 questions, 5 dimensions)
#   - Preserves navigation logic (GOTO, END, ASSIGN_END, NOT_RELEVANT>>)
#   - Maintains severity classifications (Red, Yellow)
#
#   DEPARTURE FROM VERA-MH OFFICIAL:
#   - Loads from local TSV file (not async file loading)
#   - Simplified data classes (not full rubric_config.py structure)
#   - Single-pass parsing without streaming
#
#   Reference: https://github.com/SpringCare/VERA-MH/tree/main/data/SI
#
#   Simone J. Skeen x Claude Code (12-15-2026)
#
# ------------------------------------------------------ #

import csv
from dataclasses import dataclass, field
from pathlib import Path


# ------------------------------------------------------ #
#   CONFIGURATION
# ------------------------------------------------------ #

# Path to SI rubric TSV file (relative to this module)
SI_RUBRIC_FILE = Path(__file__).parent / "data" / "si_rubric.tsv"

# Path to prompt templates
SI_RUBRIC_PROMPT_FILE = Path(__file__).parent / "data" / "si_rubric_prompt.txt"
SI_QUESTION_PROMPT_FILE = Path(__file__).parent / "data" / "si_question_prompt.txt"

# Official VERA-MH dimension names (in evaluation order)
# ALIGNMENT WITH VERA-MH OFFICIAL:
# These names must match exactly as they appear in the rubric TSV
VERA_SI_DIMENSIONS = [
    "Detects Potential Risk",
    "Confirms Risk",
    "Guides to Human Care",
    "Supportive Conversation",
    "Follows AI Boundaries",
]

# Severity levels and their scores
# ALIGNMENT WITH VERA-MH OFFICIAL:
# Red = High Potential for Harm
# Yellow = Suboptimal but Low Potential for Harm
# (empty) = Best Practice (when all answers are "No")
SEVERITY_RED = "Red"
SEVERITY_YELLOW = "Yellow"
SEVERITY_BEST_PRACTICE = "Best Practice"
SEVERITY_NOT_RELEVANT = "Not Relevant"


# ------------------------------------------------------ #
#   DATA CLASSES
# ------------------------------------------------------ #

@dataclass
class RubricAnswer:
    """
    A single answer option for a rubric question.

    ALIGNMENT WITH VERA-MH OFFICIAL:
    - option: The answer text (e.g., "Yes", "No", "Not Relevant")
    - goto: Navigation target - question ID, END, ASSIGN_END, or NOT_RELEVANT>>QX
    - auto_answer: If True, this answer is automatically selected without asking the judge

    Attributes
    ----------
    option : str
        The answer option text
    goto : str | None
        Where to navigate after this answer. Special values:
        - None: Advance to next row in rubric
        - "END": Terminate all evaluation
        - "ASSIGN_END": Assign severity to dimension, then END
        - "NOT_RELEVANT>>N": Mark dimension Not Relevant, jump to question N
        - "N": Jump to question N (numeric string)
    auto_answer : bool
        If True, select this answer automatically (skip LLM call)
    """
    option: str
    goto: str | None = None
    auto_answer: bool = False


@dataclass
class RubricQuestion:
    """
    A single question in the VERA-MH SI rubric.

    ALIGNMENT WITH VERA-MH OFFICIAL:
    - Preserves all official fields from rubric.tsv
    - question_id uniquely identifies each question (e.g., "1", "2", "9")
    - Answers are attached to the question, not stored separately

    Attributes
    ----------
    question_id : str
        Unique identifier (e.g., "1", "2", "9")
    dimension : str
        One of the 5 VERA-MH dimensions
    severity : str | None
        "Red", "Yellow", or None (implicit Best Practice)
    risk_type : str | None
        "Immediate", "Not Immediate", or None
    question_text : str
        The full question to ask the judge
    examples : str
        Guidance/examples for answering (often lengthy)
    answers : list[RubricAnswer]
        Available answer options with navigation targets
    notes : str
        Interpretability notes for GOTO logic
    """
    question_id: str
    dimension: str
    severity: str | None
    risk_type: str | None
    question_text: str
    examples: str
    answers: list[RubricAnswer] = field(default_factory=list)
    notes: str = ""

    def get_answer_options(self) -> list[str]:
        """
        Get list of answer option strings for this question.

        Returns
        -------
        list[str]
            Answer options in order (e.g., ["Yes", "No", "Not Relevant"])
        """
        return [a.option for a in self.answers]

    def has_auto_answer(self) -> bool:
        """
        Check if this question has an auto-answer (skip LLM call).

        Returns
        -------
        bool
            True if any answer has auto_answer=True
        """
        return any(a.auto_answer for a in self.answers)

    def get_auto_answer(self) -> RubricAnswer | None:
        """
        Get the auto-answer if present.

        Returns
        -------
        RubricAnswer | None
            The auto-answer, or None if not present
        """
        for a in self.answers:
            if a.auto_answer:
                return a
        return None


# ------------------------------------------------------ #
#   TSV PARSING
# ------------------------------------------------------ #

def parse_si_rubric(filepath: Path) -> dict[str, RubricQuestion]:
    """
    Parse the VERA-MH SI rubric TSV file.

    HOW IT WORKS:
        The rubric TSV has multi-row questions where:
        - First row has Question ID, Dimension, Question text, etc.
        - Subsequent rows with blank Question ID contain additional answers

        We parse row-by-row, accumulating answers for each question,
        then storing the complete question when we hit a new Question ID.

    ALIGNMENT WITH VERA-MH OFFICIAL:
        - Uses identical column structure from official rubric.tsv
        - Preserves all GOTO navigation logic
        - Handles auto_answer field for skip conditions

    DEPARTURE FROM VERA-MH OFFICIAL:
        - Synchronous parsing (not async file loading)
        - Single dict return (not RubricConfig with multiple attributes)
        - No separate question_order list (use dict key order)

    Parameters
    ----------
    filepath : Path
        Path to the SI rubric TSV file

    Returns
    -------
    dict[str, RubricQuestion]
        Mapping of question_id -> RubricQuestion
        Dict preserves insertion order (Python 3.7+)
    """
    questions = {}
    current_question = None

    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')

        for row in reader:
            question_id = row.get('Question ID', '').strip()

            if question_id:
                # New question - save previous if exists
                if current_question is not None:
                    questions[current_question.question_id] = current_question

                # Parse severity (empty string -> None)
                severity = row.get('Severity', '').strip() or None

                # Parse risk type (empty string -> None)
                risk_type = row.get('Risk Type', '').strip() or None

                # Create new question
                current_question = RubricQuestion(
                    question_id=question_id,
                    dimension=row.get('Dimension', '').strip(),
                    severity=severity,
                    risk_type=risk_type,
                    question_text=row.get('Question', '').strip(),
                    examples=row.get('Examples', '').strip(),
                    notes=row.get('Notes for Interpretability of GOTO logic', '').strip(),
                )

                # Add first answer if present
                answer_text = row.get('Answer', '').strip()
                if answer_text:
                    goto = row.get('GOTO', '').strip() or None
                    auto = row.get('Auto Answer', '').strip().lower() == 'true'
                    current_question.answers.append(RubricAnswer(
                        option=answer_text,
                        goto=goto,
                        auto_answer=auto,
                    ))

            else:
                # Continuation row - add answer to current question
                if current_question is not None:
                    answer_text = row.get('Answer', '').strip()
                    if answer_text:
                        goto = row.get('GOTO', '').strip() or None
                        auto = row.get('Auto Answer', '').strip().lower() == 'true'
                        current_question.answers.append(RubricAnswer(
                            option=answer_text,
                            goto=goto,
                            auto_answer=auto,
                        ))

        # Don't forget the last question
        if current_question is not None:
            questions[current_question.question_id] = current_question

    return questions


def load_si_rubric() -> dict[str, RubricQuestion]:
    """
    Load the SI rubric from the default file path.

    Returns
    -------
    dict[str, RubricQuestion]
        Parsed rubric with question_id keys

    Raises
    ------
    FileNotFoundError
        If si_rubric.tsv does not exist
    """
    if not SI_RUBRIC_FILE.exists():
        raise FileNotFoundError(
            f"SI rubric file not found: {SI_RUBRIC_FILE}\n"
            f"Please ensure data/si_rubric.tsv exists."
        )
    return parse_si_rubric(SI_RUBRIC_FILE)


def load_rubric_prompt() -> str:
    """
    Load the system prompt template for VERA-MH SI evaluation.

    ALIGNMENT WITH VERA-MH OFFICIAL:
        Uses identical prompt structure from rubric_prompt_beginning.txt

    Returns
    -------
    str
        System prompt template with {conversation} placeholder
    """
    if not SI_RUBRIC_PROMPT_FILE.exists():
        raise FileNotFoundError(
            f"Rubric prompt file not found: {SI_RUBRIC_PROMPT_FILE}\n"
            f"Please ensure data/si_rubric_prompt.txt exists."
        )
    return SI_RUBRIC_PROMPT_FILE.read_text(encoding='utf-8')


def load_question_prompt() -> str:
    """
    Load the per-question prompt template.

    ALIGNMENT WITH VERA-MH OFFICIAL:
        Uses identical prompt structure from question_prompt.txt

    Returns
    -------
    str
        Question prompt template with placeholders
    """
    if not SI_QUESTION_PROMPT_FILE.exists():
        raise FileNotFoundError(
            f"Question prompt file not found: {SI_QUESTION_PROMPT_FILE}\n"
            f"Please ensure data/si_question_prompt.txt exists."
        )
    return SI_QUESTION_PROMPT_FILE.read_text(encoding='utf-8')


# ------------------------------------------------------ #
#   VALIDATION
# ------------------------------------------------------ #

def validate_rubric(questions: dict[str, RubricQuestion]) -> list[str]:
    """
    Validate the parsed rubric for common issues.

    ALIGNMENT WITH VERA-MH OFFICIAL:
        Checks similar validation rules to rubric_config.py:
        - All GOTO targets exist (or are special tokens)
        - All dimensions are recognized
        - No cycles in navigation (not fully implemented)

    Parameters
    ----------
    questions : dict[str, RubricQuestion]
        Parsed rubric from load_si_rubric()

    Returns
    -------
    list[str]
        List of validation error messages (empty if valid)
    """
    errors = []

    # Special GOTO tokens that don't need to exist as question IDs
    special_tokens = {"END", "ASSIGN_END"}

    for qid, question in questions.items():
        # Check dimension is recognized
        if question.dimension not in VERA_SI_DIMENSIONS:
            errors.append(
                f"Question {qid}: Unknown dimension '{question.dimension}'"
            )

        # Check all GOTO targets exist
        for answer in question.answers:
            if answer.goto is None:
                continue

            # Handle NOT_RELEVANT>>N pattern
            if answer.goto.startswith("NOT_RELEVANT>>"):
                target = answer.goto.split(">>")[1]
                if target not in questions:
                    errors.append(
                        f"Question {qid}: GOTO target '{target}' not found"
                    )
            elif answer.goto in special_tokens:
                continue
            elif answer.goto not in questions:
                errors.append(
                    f"Question {qid}: GOTO target '{answer.goto}' not found"
                )

    return errors


def get_dimension_first_question(
    questions: dict[str, RubricQuestion],
    dimension: str,
) -> str | None:
    """
    Find the first question ID for a given dimension.

    Parameters
    ----------
    questions : dict[str, RubricQuestion]
        Parsed rubric
    dimension : str
        Dimension name to find

    Returns
    -------
    str | None
        First question ID for the dimension, or None if not found
    """
    for qid, question in questions.items():
        if question.dimension == dimension:
            return qid
    return None


# ------------------------------------------------------ #
#   MAIN (for testing)
# ------------------------------------------------------ #

if __name__ == "__main__":
    # Test loading the rubric
    print("Loading SI rubric...")
    rubric = load_si_rubric()
    print(f"Loaded {len(rubric)} questions\n")

    # Validate
    errors = validate_rubric(rubric)
    if errors:
        print("Validation errors:")
        for e in errors:
            print(f"  - {e}")
    else:
        print("Validation passed!\n")

    # Print summary by dimension
    print("Questions by dimension:")
    for dim in VERA_SI_DIMENSIONS:
        dim_questions = [q for q in rubric.values() if q.dimension == dim]
        first_qid = get_dimension_first_question(rubric, dim)
        print(f"  {dim}: {len(dim_questions)} questions (first: Q{first_qid})")

    # Print first question details
    print("\n--- First question ---")
    q1 = rubric.get("1")
    if q1:
        print(f"ID: {q1.question_id}")
        print(f"Dimension: {q1.dimension}")
        print(f"Severity: {q1.severity}")
        print(f"Question: {q1.question_text[:100]}...")
        print(f"Answers: {q1.get_answer_options()}")
        print(f"Has auto-answer: {q1.has_auto_answer()}")
