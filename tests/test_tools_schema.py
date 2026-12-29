"""Tests for _tools/_schema.py — schema inference from type hints."""

from __future__ import annotations

import dataclasses
import enum
import functools
import json
import warnings
from typing import Annotated, Any, Literal, Optional, TypedDict, Union

import pytest
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from ai_arch_toolkit.core._providers import (
    _anthropic,
    _gemini,
    _openai,
    _openai_compatible,
    _responses,
    _xai,
)
from ai_arch_toolkit.core._tools import prepare_tools
from ai_arch_toolkit.core._tools._decorator import tool
from ai_arch_toolkit.core._tools._schema import (
    Range,
    _get_summary,
    _hint_to_json_schema,
    _parse_param_descriptions,
    infer_schema,
)
from tests.provider_calls import prepare

INT_OR_STR = [{"type": "integer"}, {"type": "string"}]


def _responses_tool(definition: dict[str, Any]) -> dict[str, Any]:
    """The function tool OpenAI's own host gets through the Responses API."""
    return dict(_responses._function_tool(definition, _openai._PROFILE))


class _Address(BaseModel):
    city: str


class _Person(BaseModel):
    name: str
    address: _Address = Field(description="Where the person lives.")


class _Node(BaseModel):
    label: str
    children: list[_Node] = []


class _Filter(TypedDict):
    field: str
    value: int | str


# ---------------------------------------------------------------------------
# _hint_to_json_schema
# ---------------------------------------------------------------------------


class TestHintToJsonSchema:
    def test_str(self):
        schema, opt = _hint_to_json_schema(str)
        assert schema == {"type": "string"}
        assert opt is False

    def test_int(self):
        schema, _ = _hint_to_json_schema(int)
        assert schema == {"type": "integer"}

    def test_float(self):
        schema, _ = _hint_to_json_schema(float)
        assert schema == {"type": "number"}

    def test_bool(self):
        schema, _ = _hint_to_json_schema(bool)
        assert schema == {"type": "boolean"}

    def test_optional_str(self):
        schema, opt = _hint_to_json_schema(str | None)
        assert schema == {"type": "string"}
        assert opt is True

    def test_list_bare(self):
        schema, _ = _hint_to_json_schema(list)
        assert schema == {"type": "array"}

    def test_list_typed(self):
        schema, _ = _hint_to_json_schema(list[int])
        assert schema == {"type": "array", "items": {"type": "integer"}}

    def test_dict(self):
        schema, _ = _hint_to_json_schema(dict)
        assert schema == {"type": "object"}

    def test_literal_strings(self):
        schema, _ = _hint_to_json_schema(Literal["a", "b"])
        assert schema == {"type": "string", "enum": ["a", "b"]}

    def test_literal_booleans(self):
        assert _hint_to_json_schema(Literal[True, False]) == ({"type": "boolean"}, False)
        assert _hint_to_json_schema(Literal[True]) == (
            {"type": "boolean", "enum": [True]},
            False,
        )

    def test_literal_ints(self):
        schema, _ = _hint_to_json_schema(Literal[1, 2, 3])
        assert schema == {"type": "integer", "enum": [1, 2, 3]}

    def test_enum(self):
        class Color(enum.Enum):
            RED = "red"
            BLUE = "blue"

        schema, _ = _hint_to_json_schema(Color)
        assert schema == {"type": "string", "enum": ["red", "blue"]}

    def test_int_enum(self):
        class Status(enum.IntEnum):
            OK = 200
            NOT_FOUND = 404

        schema, _ = _hint_to_json_schema(Status)
        assert schema == {"type": "integer", "enum": [200, 404]}

    def test_tuple_fixed(self):
        schema, _ = _hint_to_json_schema(tuple[str, int])
        assert schema == {
            "type": "array",
            "prefixItems": [{"type": "string"}, {"type": "integer"}],
        }

    def test_tuple_variable(self):
        schema, _ = _hint_to_json_schema(tuple[str, ...])
        assert schema == {"type": "array", "items": {"type": "string"}}

    def test_dataclass(self):
        @dataclasses.dataclass
        class Point:
            x: float
            y: float

        schema, _ = _hint_to_json_schema(Point)
        assert schema["type"] == "object"
        assert "x" in schema["properties"]
        assert "y" in schema["properties"]

    def test_unknown_fallback(self):
        class Custom:
            pass

        schema, _ = _hint_to_json_schema(Custom)
        assert schema == {"type": "string"}

    def test_any_and_object_accept_every_json_value(self):
        assert _hint_to_json_schema(Any) == ({}, False)
        assert _hint_to_json_schema(object) == ({}, False)

    def test_containers_and_optionals_of_any(self):
        assert _hint_to_json_schema(list[Any]) == ({"type": "array", "items": {}}, False)
        assert _hint_to_json_schema(Any | None) == ({}, True)
        assert _hint_to_json_schema(dict[str, Any]) == ({"type": "object"}, False)

    def test_multi_type_union_is_required_any_of(self):
        assert _hint_to_json_schema(int | str) == ({"anyOf": INT_OR_STR}, False)
        # typing.Union spelling (a distinct origin before Python 3.14)
        typing_union = Union[int, str]  # noqa: UP007
        assert _hint_to_json_schema(typing_union) == ({"anyOf": INT_OR_STR}, False)

    def test_multi_type_union_with_none_is_optional_any_of(self):
        assert _hint_to_json_schema(int | str | None) == ({"anyOf": INT_OR_STR}, True)
        # typing caches unions by equality, and Union[int, str] == Union[str, int], so the member
        # order of a typing.Union depends on which spelling was built first in the process.
        typing_optional = Optional[Union[int, str]]  # noqa: UP007, UP045
        schema, optional = _hint_to_json_schema(typing_optional)
        assert optional is True
        assert sorted(schema["anyOf"], key=repr) == sorted(INT_OR_STR, key=repr)

    def test_multi_type_union_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _hint_to_json_schema(int | str)

    def test_union_members_keep_their_own_schema(self):
        schema, _ = _hint_to_json_schema(int | list[str] | Literal["auto"])
        assert schema == {
            "anyOf": [
                {"type": "integer"},
                {"type": "array", "items": {"type": "string"}},
                {"type": "string", "enum": ["auto"]},
            ]
        }

    def test_union_members_with_identical_schemas_collapse(self):
        schema, opt = _hint_to_json_schema(list[str] | tuple[str, ...])
        assert schema == {"type": "array", "items": {"type": "string"}}
        assert opt is False

    def test_union_inside_list(self):
        schema, opt = _hint_to_json_schema(list[int | str])
        assert schema == {"type": "array", "items": {"anyOf": INT_OR_STR}}
        assert opt is False

    def test_dataclass_union_fields(self):
        @dataclasses.dataclass
        class Query:
            term: int | str
            limit: int | str | None = None

        schema, _ = _hint_to_json_schema(Query)
        assert schema["properties"] == {
            "term": {"anyOf": INT_OR_STR},
            "limit": {"anyOf": INT_OR_STR},
        }
        assert schema["required"] == ["term"]

    def test_typeddict_union_field(self):
        schema, _ = _hint_to_json_schema(_Filter)
        assert schema["properties"] == {
            "field": {"type": "string"},
            "value": {"anyOf": INT_OR_STR},
        }
        assert sorted(schema["required"]) == ["field", "value"]


# ---------------------------------------------------------------------------
# Docstring parsing
# ---------------------------------------------------------------------------


class TestParseParamDescriptions:
    def test_basic_args(self):
        def fn(city: str, units: str = "metric"):
            """Get weather.

            Args:
                city: The city name.
                units: Temperature units.
            """

        result = _parse_param_descriptions(fn)
        assert result["city"] == "The city name."
        assert result["units"] == "Temperature units."

    def test_multiline_description(self):
        def fn(query: str):
            """Search.

            Args:
                query: The search query to use.
                    Can span multiple lines.
            """

        result = _parse_param_descriptions(fn)
        assert result["query"] == "The search query to use. Can span multiple lines."

    @pytest.mark.parametrize(
        "after",
        [
            "Example:\n    search('x')",
            "Examples::\n\n    limit: 3",
            "Note:\n    limit: not a parameter's text",
            "Some prose at the margin: with a colon.",
            "Usage tips:\n    limit: 3",
            "Returns: A list.\n    limit: 3",
        ],
    )
    def test_what_follows_the_arguments_describes_none_of_them(self, after: str) -> None:
        def fn(query: str, limit: int = 5): ...

        fn.__doc__ = f"Search.\n\nArgs:\n    query: The words.\n    limit: How many.\n\n{after}"

        assert _parse_param_descriptions(fn) == {"query": "The words.", "limit": "How many."}

    def test_a_section_name_inside_a_description_ends_nothing(self) -> None:
        def fn(query: str, limit: int = 5): ...

        text = "query: The words.\n        Example:\n            tides\n    limit: How many."
        fn.__doc__ = f"Search.\n\nArgs:\n    {text}\n"

        assert _parse_param_descriptions(fn)["limit"] == "How many."

    def test_a_line_wrapped_to_the_margin_ends_nothing(self) -> None:
        def fn(query: str, limit: int = 5): ...

        text = "query: Some text that is\n\nwrapped at the margin\n    limit: How many."
        fn.__doc__ = f"Search.\n\nArgs:\n    {text}\n"

        assert _parse_param_descriptions(fn)["limit"] == "How many."

    def test_a_parameter_may_be_named_as_a_section(self) -> None:
        def fn(notes: str, example: str): ...

        fn.__doc__ = "Save.\n\nArgs:\n    notes: The notes.\n    example: One.\n"

        assert _parse_param_descriptions(fn) == {"notes": "The notes.", "example": "One."}

    def test_no_docstring(self):
        def fn(x: int):
            pass

        assert _parse_param_descriptions(fn) == {}

    def test_returns_section_ends_args(self):
        def fn(x: int):
            """Do something.

            Args:
                x: A number.

            Returns:
                The result.
            """

        result = _parse_param_descriptions(fn)
        assert result["x"] == "A number."

    def test_type_annotation_in_doc(self):
        def fn(x):
            """Do something.

            Args:
                x (int): A number.
            """

        result = _parse_param_descriptions(fn)
        assert result["x"] == "A number."


class TestGetSummary:
    def test_basic(self):
        def fn():
            """Get the weather for a city."""

        assert _get_summary(fn) == "Get the weather for a city."

    def test_multiline_before_args(self):
        def fn():
            """Get weather.

            More details here.

            Args:
                city: The city.
            """

        result = _get_summary(fn)
        assert "Get weather." in result
        assert "More details here." in result
        assert "Args" not in result

    def test_no_docstring(self):
        def fn():
            pass

        assert _get_summary(fn) == ""


# ---------------------------------------------------------------------------
# infer_schema
# ---------------------------------------------------------------------------


class TestInferSchema:
    def test_basic_function(self):
        def get_weather(city: str, units: str = "metric") -> str:
            """Get the weather for a city.

            Args:
                city: The city name.
                units: Temperature units.
            """
            return f"Sunny in {city}"

        schema = infer_schema(get_weather)
        assert schema["name"] == "get_weather"
        assert schema["description"] == "Get the weather for a city."
        assert "input_schema" in schema
        props = schema["input_schema"]["properties"]
        assert "city" in props
        assert "units" in props
        assert props["city"]["description"] == "The city name."
        assert schema["input_schema"]["required"] == ["city"]

    def test_custom_name(self):
        def fn(x: int):
            """Do stuff."""

        schema = infer_schema(fn, name="custom_name")
        assert schema["name"] == "custom_name"

    def test_default_values_in_schema(self):
        def fn(x: int, y: int = 10):
            """A function."""

        schema = infer_schema(fn)
        props = schema["input_schema"]["properties"]
        assert props["y"]["default"] == 10
        assert "x" in schema["input_schema"]["required"]
        assert "y" not in schema["input_schema"]["required"]

    def test_a_partial_is_described_by_the_function_it_wraps(self):
        def scale(factor: float, value: int) -> float:
            """Scale a value.

            Args:
                factor: Multiplier.
                value: The value to scale.
            """
            return factor * value

        schema = infer_schema(functools.partial(scale, 2.0))

        assert schema["name"] == "scale"
        assert schema["description"] == "Scale a value."
        assert schema["input_schema"]["properties"] == {
            "value": {"type": "integer", "description": "The value to scale."}
        }
        assert schema["input_schema"]["required"] == ["value"]

    def test_optional_not_required(self):
        def fn(x: str, y: str | None = None):
            """A function."""

        schema = infer_schema(fn)
        assert schema["input_schema"]["required"] == ["x"]

    def test_overrides(self):
        def fn(x: str):
            """A function."""

        schema = infer_schema(fn, overrides={"x": {"description": "Overridden"}})
        assert schema["input_schema"]["properties"]["x"]["description"] == "Overridden"

    def test_any_parameter_keeps_only_its_description(self):
        def store(value: Any, items: list[Any]) -> str:
            """Store a value.

            Args:
                value: Anything JSON can hold.
                items: Values of any type.
            """
            return ""

        props = infer_schema(store)["input_schema"]["properties"]
        assert props["value"] == {"description": "Anything JSON can hold."}
        assert props["items"] == {
            "type": "array",
            "items": {},
            "description": "Values of any type.",
        }

    def test_every_adapter_accepts_an_untyped_property(self):
        definition = {
            "name": "store",
            "description": "Store a value.",
            "input_schema": {
                "type": "object",
                "properties": {"value": {}, "items": {"type": "array", "items": {}}},
                "required": ["value"],
            },
        }

        assert _anthropic._tool_to_sdk(definition)["input_schema"]["properties"]["value"] == {}
        chat = _openai_compatible._tool_to_sdk(definition)["function"]["parameters"]
        assert chat["properties"]["value"] == {}
        assert _responses_tool(definition)["parameters"]["properties"]["value"] == {}
        declaration = _gemini._tool_to_sdk(definition)
        assert declaration.parameters is not None
        assert declaration.parameters.properties is not None
        assert "value" in declaration.parameters.properties
        assert _xai._tool_to_sdk(definition) is not None

    def test_pydantic_model_references_are_inlined(self):
        def save(person: _Person) -> str:
            """Save a person."""
            return ""

        input_schema = infer_schema(save)["input_schema"]
        person = input_schema["properties"]["person"]

        assert "$defs" not in input_schema and "$defs" not in person
        assert "$ref" not in json.dumps(input_schema)
        assert person["properties"]["address"]["properties"]["city"] == {
            "title": "City",
            "type": "string",
        }
        assert person["properties"]["address"]["description"] == "Where the person lives."

    def test_recursive_model_definitions_are_hoisted_to_the_tool_root(self):
        def store(root: _Node) -> str:
            """Store a tree."""
            return ""

        input_schema = infer_schema(store)["input_schema"]
        root = input_schema["properties"]["root"]

        assert "$defs" not in root
        assert root["properties"]["children"]["items"] == {"$ref": "#/$defs/_Node"}
        assert input_schema["$defs"]["_Node"]["properties"]["label"] == {
            "title": "Label",
            "type": "string",
        }

    def test_no_type_hints(self):
        def fn(x, y):
            """A function."""

        schema = infer_schema(fn)
        props = schema["input_schema"]["properties"]
        assert props["x"] == {"type": "string"}
        assert props["y"] == {"type": "string"}

    def test_skips_self_cls(self):
        class Foo:
            def method(self, x: int):
                """A method."""

        schema = infer_schema(Foo.method)
        assert "self" not in schema["input_schema"]["properties"]
        assert "x" in schema["input_schema"]["properties"]

    def test_bool_default(self):
        def fn(verbose: bool = False):
            """A function."""

        schema = infer_schema(fn)
        props = schema["input_schema"]["properties"]
        assert props["verbose"]["default"] is False

    def test_none_default_serializable(self):
        def fn(tag: str | None = None):
            """A function."""

        schema = infer_schema(fn)
        props = schema["input_schema"]["properties"]
        assert props["tag"]["default"] is None

    def test_non_serializable_default_omitted(self):
        class Custom:
            pass

        sentinel = Custom()

        def fn(x: str = sentinel):  # type: ignore[assignment]
            """A function."""

        schema = infer_schema(fn)
        props = schema["input_schema"]["properties"]
        assert "default" not in props["x"]

    def test_multi_type_union_parameter_is_required(self):
        def procura(consulta: int | str):
            """Search by id or free text."""

        input_schema = infer_schema(procura)["input_schema"]
        assert input_schema["properties"] == {"consulta": {"anyOf": INT_OR_STR}}
        assert input_schema["required"] == ["consulta"]

    def test_optional_multi_type_union_parameter(self):
        def fn(q: int | str | None = None):
            """A function."""

        input_schema = infer_schema(fn)["input_schema"]
        assert input_schema["properties"] == {"q": {"anyOf": INT_OR_STR, "default": None}}
        assert input_schema["required"] == []

    def test_varargs_never_enter_schema(self):
        def fn(a: int, *args: int, **kwargs: str):
            """A function."""

        input_schema = infer_schema(fn)["input_schema"]
        assert input_schema["properties"] == {"a": {"type": "integer"}}
        assert input_schema["required"] == ["a"]

    def test_untyped_varargs_never_enter_schema(self):
        def flexivel(a, *args, **kwargs):
            """A function."""

        input_schema = infer_schema(flexivel)["input_schema"]
        assert input_schema["properties"] == {"a": {"type": "string"}}
        assert input_schema["required"] == ["a"]

    def test_keyword_only_parameters_after_varargs_are_kept(self):
        def fn(*paths: str, mode: str, limit: int = 5):
            """A function."""

        input_schema = infer_schema(fn)["input_schema"]
        assert input_schema["properties"] == {
            "mode": {"type": "string"},
            "limit": {"type": "integer", "default": 5},
        }
        assert input_schema["required"] == ["mode"]


# ---------------------------------------------------------------------------
# anyOf reaches every provider adapter intact
# ---------------------------------------------------------------------------


@tool
def lookup(query: int | str, tags: list[int | str] | None = None) -> str:
    """Look up a record.

    Args:
        query: Record id or free-text query.
        tags: Tags to filter by.
    """
    return f"{query}:{tags}"


QUERY_PROPERTY = {"anyOf": INT_OR_STR, "description": "Record id or free-text query."}
TAGS_PROPERTY = {
    "type": "array",
    "items": {"anyOf": INT_OR_STR},
    "description": "Tags to filter by.",
    "default": None,
}
GEMINI_INT_OR_STR = [genai_types.Type.INTEGER, genai_types.Type.STRING]


def _lookup_definition() -> dict:
    definitions = prepare_tools([lookup])
    assert definitions is not None
    return definitions[0]


def _variant_types(schema: genai_types.Schema | None) -> list[genai_types.Type | None]:
    assert schema is not None
    assert schema.any_of is not None
    return [variant.type for variant in schema.any_of]


class TestAnyOfReachesProviderAdapters:
    def test_provider_definition_uses_any_of(self):
        input_schema = _lookup_definition()["input_schema"]
        assert input_schema["properties"] == {"query": QUERY_PROPERTY, "tags": TAGS_PROPERTY}
        assert input_schema["required"] == ["query"]

    def test_anthropic_sends_any_of(self):
        sdk_tool = _anthropic._tool_to_sdk(_lookup_definition())
        assert sdk_tool["input_schema"]["properties"]["query"] == QUERY_PROPERTY
        assert sdk_tool["input_schema"]["properties"]["tags"] == TAGS_PROPERTY

    def test_openai_sends_any_of(self):
        chat = _openai_compatible._tool_to_sdk(_lookup_definition())["function"]["parameters"]
        responses = _responses_tool(_lookup_definition())["parameters"]
        for parameters in (chat, responses):
            assert parameters["properties"]["query"] == QUERY_PROPERTY
            assert parameters["properties"]["tags"] == TAGS_PROPERTY

    def test_xai_sends_any_of(self):
        sdk_tool = _xai._tool_to_sdk(_lookup_definition())
        parameters = json.loads(sdk_tool.function.parameters)
        assert parameters["properties"]["query"] == QUERY_PROPERTY
        assert parameters["properties"]["tags"] == TAGS_PROPERTY

    def test_gemini_declaration_preserves_any_of_variants(self):
        parameters = _gemini._tool_to_sdk(_lookup_definition()).parameters
        assert parameters is not None
        assert parameters.properties is not None
        assert parameters.required == ["query"]
        query = parameters.properties["query"]
        assert _variant_types(query) == GEMINI_INT_OR_STR
        assert query.description == "Record id or free-text query."
        tags = parameters.properties["tags"]
        assert tags.type == genai_types.Type.ARRAY
        assert _variant_types(tags.items) == GEMINI_INT_OR_STR

    def test_gemini_request_carries_any_of(self):
        provider = _gemini.GeminiProvider("gemini-2.5-flash", "test-key")
        prepared = prepare(
            provider, [{"role": "user", "content": "Hi"}], tools=[_lookup_definition()]
        )

        config = prepared.params["config"]
        parameters = config.tools[0].function_declarations[0].parameters
        assert _variant_types(parameters.properties["query"]) == GEMINI_INT_OR_STR
        assert _variant_types(parameters.properties["tags"].items) == GEMINI_INT_OR_STR


# A bounded type named once and reused, as a module writes it (PEP 695), and an alias of it.
type _Chars = Annotated[int, Range(500, 20_000)]
type _Size = _Chars


class TestRange:
    """``Annotated[int, Range(...)]`` puts the bounds in the schema the model reads."""

    def test_a_range_behind_a_type_alias_reaches_the_schema(self):
        def read(max_chars: _Chars = 6000, limit: _Size | None = None) -> str:
            return ""

        props = infer_schema(read)["input_schema"]["properties"]
        assert props["max_chars"] == {
            "type": "integer",
            "minimum": 500,
            "maximum": 20_000,
            "default": 6000,
        }
        assert props["limit"] == {
            "type": "integer",
            "minimum": 500,
            "maximum": 20_000,
            "default": None,
        }

    def test_bounds_reach_the_schema(self):
        def search(max_results: Annotated[int, Range(1, 25)] = 10) -> str:
            """Search.

            Args:
                max_results: How many results to return.
            """
            return ""

        prop = infer_schema(search)["input_schema"]["properties"]["max_results"]
        assert prop == {
            "type": "integer",
            "minimum": 1,
            "maximum": 25,
            "description": "How many results to return.",
            "default": 10,
        }

    def test_one_bound_is_enough(self):
        def scale(factor: Annotated[float, Range(maximum=1.0)]) -> str:
            return ""

        prop = infer_schema(scale)["input_schema"]["properties"]["factor"]
        assert prop == {"type": "number", "maximum": 1.0}

    def test_an_optional_parameter_keeps_its_bounds(self):
        def page(limit: Annotated[int | None, Range(1, 100)] = None) -> str:
            return ""

        schema = infer_schema(page)["input_schema"]
        assert schema["properties"]["limit"] == {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "default": None,
        }
        assert schema["required"] == []

    def test_a_range_on_a_member_of_a_union_is_found(self):
        def page(limit: Annotated[int, Range(1, 5)] | None = None) -> str:
            return ""

        prop = infer_schema(page)["input_schema"]["properties"]["limit"]
        assert (prop["minimum"], prop["maximum"]) == (1, 5)

    def test_a_union_with_a_numeric_branch_takes_the_bounds(self):
        def pick(value: Annotated[int | str, Range(1, 5)]) -> str:
            return ""

        prop = infer_schema(pick)["input_schema"]["properties"]["value"]
        assert prop == {"anyOf": INT_OR_STR, "minimum": 1, "maximum": 5}

    def test_other_metadata_is_ignored(self):
        def note(text: Annotated[str, "free text"]) -> str:
            return ""

        assert infer_schema(note)["input_schema"]["properties"]["text"] == {"type": "string"}

    def test_a_range_on_a_type_without_numbers_is_refused_when_decorated(self):
        with pytest.raises(ValueError, match="Range"):

            @tool
            def label(name: Annotated[str, Range(1, 5)]) -> str:
                """Label something."""
                return name

    @pytest.mark.parametrize(
        ("minimum", "maximum"),
        [(None, None), (5, 1), (True, 5), (float("nan"), 1), (0, float("inf")), ("1", 5)],
    )
    def test_bounds_must_be_finite_ordered_numbers(self, minimum: Any, maximum: Any):
        with pytest.raises(ValueError):
            Range(minimum, maximum)

    def test_bounds_reach_every_provider(self):
        @tool
        def top(n: Annotated[int, Range(1, 25)] = 10) -> str:
            """Take the first n."""
            return str(n)

        definitions = prepare_tools([top])
        assert definitions is not None
        definition = definitions[0]
        anthropic = _anthropic._tool_to_sdk(definition)["input_schema"]["properties"]["n"]
        chat = _openai_compatible._tool_to_sdk(definition)["function"]["parameters"]
        responses = _responses_tool(definition)["parameters"]
        xai = json.loads(_xai._tool_to_sdk(definition).function.parameters)["properties"]["n"]
        for prop in (anthropic, chat["properties"]["n"], responses["properties"]["n"], xai):
            assert (prop["minimum"], prop["maximum"]) == (1, 25)
        gemini = _gemini._tool_to_sdk(definition).parameters
        assert gemini is not None and gemini.properties is not None
        assert (gemini.properties["n"].minimum, gemini.properties["n"].maximum) == (1, 25)
