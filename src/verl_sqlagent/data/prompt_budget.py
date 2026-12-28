"""One deterministic schema budget shared by both frozen-model diagnostics."""

import re

MULTI = (
    "Answer the question with one read-only SQLite query. "
    "You may use execute_sql(sql) to inspect the database in turns 1-4. "
    "Call only one tool per turn. "
    "On turn 5 at the latest, submit <solution>SELECT ...;</solution> "
    "without further tool calls.\n"
)
SINGLE = (
    "Answer the question with one read-only SQLite query. "
    "Submit <solution>SELECT ...;</solution> in this turn without tool calls.\n"
)
MAX_PROMPT = 2048
MAX_RESPONSE = 3072


def chat_ids(tokenizer, content, schemas=None):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tools=schemas,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )


def single_turn(prompt):
    if not prompt.startswith(MULTI):
        raise ValueError("unexpected prompt version")
    return SINGLE + prompt[len(MULTI) :]


def bounded_prompt(ddl, question, evidence, count, limit=MAX_PROMPT):
    """Never truncate the user question. Fall back to a shared index if DDL is too large."""

    def make(schema):
        return MULTI + f"Schema:\n{schema}\nEvidence: {evidence or ''}\nQuestion: {question}"

    prompt = make(ddl)
    original = count(prompt)
    if original <= limit:
        return prompt, original, "full"
    # First remove optional whitespace and quotes around simple identifiers in displayed DDL.
    compact = re.sub(r'"([a-zA-Z_]\w*)"', r"\1", ddl).replace(", ", ",")
    if count(make(compact)) <= limit:
        return make(compact), original, "compact"
    # For very large databases, retain an index and rank whole table descriptions by
    # lexical overlap with the two public inputs. Never consult answers or sample values.
    lines = ddl.splitlines()
    tables = []
    for line in lines:
        match = re.match(r'CREATE TABLE ("(?:[^"]|"")*") ', line)
        if not match:
            raise ValueError("expected one CREATE TABLE per line")
        tables.append(match[1])
    words = set(re.findall("[a-z0-9]+", f"{question} {evidence}".lower()))

    def priority(i):
        return -sum(len(s) for s in words.intersection(re.findall("[a-z0-9]+", lines[i].lower())))

    index = "Tables: " + ", ".join(tables) + ". Partial definitions below."
    chosen = []
    for i in sorted(range(len(lines)), key=priority):
        candidate = "\n".join([index, *chosen, lines[i]])
        if count(make(candidate)) <= limit:
            chosen.append(lines[i])
    prompt = make("\n".join([index, *chosen]))
    if count(prompt) > limit:
        raise ValueError("question, evidence and table index exceed prompt budget")
    return prompt, original, "partial"
