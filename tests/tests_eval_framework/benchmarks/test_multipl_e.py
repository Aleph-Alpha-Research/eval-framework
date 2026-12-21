"""Specification of how a MultiPL-E generation becomes the scored answer.

The prompt opens a function and the tests close it, so the answer is the function body alone.
"""

import pytest

from eval_framework.benchmarks.multipl_e import _extractor


def test_java_answer_ends_at_the_stop_token_that_closes_the_function() -> None:
    generation = "        return a + b;\n    }\n    public static void main(String[] args) {"

    assert _extractor("java")(generation) == "        return a + b;"


@pytest.mark.parametrize(
    "generation",
    [
        " return a + b; }\n    \n}\n",
        " return a + b; }",
        " return a + b; } }",
    ],
)
def test_java_answer_ends_where_a_one_line_body_closes_the_function(generation: str) -> None:
    assert _extractor("java")(generation) == " return a + b; "


def test_java_answer_keeps_blocks_opened_in_the_body() -> None:
    generation = " if (a > b) { return a; } return b; }\n    \n}\n"

    assert _extractor("java")(generation) == " if (a > b) { return a; } return b; "


@pytest.mark.parametrize(
    "body",
    [
        ' return s.equals("}") ? 1 : 0; ',
        " return c == '}' ? 1 : 0; ",
        ' return s.equals("\\"}") ? 1 : 0; ',
        " /* } */ return 0; ",
        " // closes with }\n        return 0; ",
    ],
)
def test_java_braces_in_literals_and_comments_do_not_close_the_function(body: str) -> None:
    assert _extractor("java")(body + "}\n    \n}\n") == body


def test_java_answer_may_close_the_function_and_leave_a_helper_method_open() -> None:
    generation = " return twice(a); }\n    public static long twice(long a) {\n        return 2 * a;"

    assert _extractor("java")(generation) == generation


def test_java_answer_with_a_closed_helper_method_ends_before_the_helper_closes() -> None:
    generation = " return twice(a); }\n    static long twice(long a) { return 2 * a; }   }"

    assert _extractor("java")(generation) == " return twice(a); }\n    static long twice(long a) { return 2 * a; "


def test_other_languages_are_trimmed_at_stop_tokens_only() -> None:
    generation = "    return a + b; }\n    \n}\n"

    assert _extractor("php")(generation) == generation
