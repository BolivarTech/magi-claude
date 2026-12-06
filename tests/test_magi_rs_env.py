# Author: Julian Bolivar
# Version: 8.0.0
# Date: 2026-11-21
"""Tests for the allowlisted child environment of magi-rs (MS3 Task 1)."""

import os
import sys

import pytest

from magi_key import MagiKey
from magi_rs_env import PASSPHRASE_VARIABLE, EnvironmentPolicy
from magi_rs_vault import VAULT_KEY_NAMES

_API_KEY_NAMES = (
    "OPENAI_API_KEY",
    "MAGI_API_KEY",
    "CODE_REVIEW_API_KEY",
    "EMBEDDING_API_KEY",
    "DECISION_API_KEY",
)


def test_the_built_environment_holds_NOTHING_beyond_the_allowlist():
    # THE test of this task, and the one the first draft was missing. Asserting
    # `"MAGI_PASSPHRASE" not in built` passes for an implementation that copies
    # the WHOLE parent environment minus that one name -- a denylist wearing an
    # allowlist's costume, and a leak for every variable nobody thought of.
    # Set EQUALITY is what makes the guarantee real.
    parent = {
        "PATH": "/usr/bin",
        "MAGI_PASSPHRASE": "hunter2",
        "ANTHROPIC_API_KEY": "sk-x",
        "SOME_FUTURE_SECRET": "y",
        "AWS_SECRET_ACCESS_KEY": "z",
    }
    assert set(EnvironmentPolicy.build(parent)) == {"PATH"}


def test_an_undeclared_LC_variable_does_NOT_travel():
    # THE test this enumeration was missing, and the gate was right to call it
    # critical: the plan REPLACED a `LC_` prefix rule with an explicit list
    # precisely because a prefix rule is the wildcard hole it refuses for
    # `OLLAMA_` -- and then shipped no test for it. An implementer who writes
    # `name.startswith("LC_")` because it is shorter passes every other test in
    # this file. This one fails.
    built = EnvironmentPolicy.build(
        {"LC_ALL": "C", "LC_PAPER": "x", "LC_TELEPHONE": "y", "PATH": "/usr/bin"}
    )
    assert built["LC_ALL"] == "C"  # declared -> inherited
    assert "LC_PAPER" not in built  # not declared -> does not travel
    assert "LC_TELEPHONE" not in built


def test_an_inherited_passphrase_never_reaches_the_child():
    env = EnvironmentPolicy.build({"MAGI_PASSPHRASE": "from-the-shell", "PATH": "/bin"})
    assert PASSPHRASE_VARIABLE not in env


def test_the_injected_key_reaches_the_child_and_wins_over_the_inherited_one():
    key = MagiKey("injected-key-value-abcdefghijklmnop")
    env = EnvironmentPolicy.build({"MAGI_PASSPHRASE": "from-the-shell"}, passphrase=key)
    assert env[PASSPHRASE_VARIABLE] == key.reveal()


def test_no_api_key_variable_ever_travels():
    parent = {name: "secret" for name in _API_KEY_NAMES}
    assert not set(EnvironmentPolicy.build(parent)) & set(_API_KEY_NAMES)


@pytest.mark.parametrize(
    "name",
    [
        "PATH",
        "HOME",
        "USERPROFILE",
        "TEMP",
        "TMP",
        "TMPDIR",
        "SYSTEMROOT",
        "COMSPEC",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LC_MESSAGES",
        "LC_NUMERIC",
        "LC_TIME",
        "LC_COLLATE",
    ],
)
def test_every_platform_variable_is_inherited(name):
    # PATH last-wins in a dict literal would clobber the parametrized entry
    # when name == "PATH"; the declared variable goes last on purpose.
    built = EnvironmentPolicy.build({"PATH": "/usr/bin", name: "value"})
    assert built[name] == "value"


@pytest.mark.parametrize(
    "name",
    ["HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"],
)
def test_proxy_variables_are_inherited_in_both_cases(name):
    built = EnvironmentPolicy.build({name: "http://proxy:8080", "PATH": "/usr/bin"})
    assert built[name] == "http://proxy:8080"


@pytest.mark.parametrize(
    "name",
    [
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
    ],
)
def test_every_ca_variable_is_inherited(name):
    # The allowlist's own risk is coming up SHORT, and this is the case that
    # bites: behind a corporate proxy with its own CA, omitting these breaks
    # ALL HTTPS with a certificate error that looks nothing like a missing
    # environment variable.
    built = EnvironmentPolicy.build({name: "/etc/ca.pem", "PATH": "/usr/bin"})
    assert built[name] == "/etc/ca.pem"


def test_the_ollama_host_is_inherited_but_no_other_ollama_variable_is():
    # Enumerated, NOT a wildcard: OLLAMA_* would silently re-open the door
    # every time upstream adds a variable, which is the denylist failure mode
    # wearing an allowlist costume.
    built = EnvironmentPolicy.build(
        {"OLLAMA_HOST": "http://nas:11434", "OLLAMA_API_KEY": "secret", "PATH": "/usr/bin"}
    )
    assert built["OLLAMA_HOST"] == "http://nas:11434"
    assert "OLLAMA_API_KEY" not in built


def test_the_dynamic_linker_variables_are_refused_on_purpose():
    # A code-injection vector: they load arbitrary shared objects into a binary
    # we JUST verified by digest, voiding R4's guarantee.
    built = EnvironmentPolicy.build(
        {
            "LD_PRELOAD": "/tmp/evil.so",
            "LD_LIBRARY_PATH": "/tmp",
            "DYLD_LIBRARY_PATH": "/tmp",
            "PATH": "/usr/bin",
        }
    )
    assert "LD_PRELOAD" not in built
    assert "LD_LIBRARY_PATH" not in built
    assert "DYLD_LIBRARY_PATH" not in built


def test_the_withheld_names_are_listed_so_a_child_failure_is_diagnosable():
    # R7: an allowlist's failure mode is a certificate or host error that looks
    # nothing like "a variable was missing". The policy therefore names what it
    # withheld -- names only, never values -- for the error message to carry.
    parent = {"PATH": "/usr/bin", "CORP_CA_HINT": "/etc/corp.pem", "MAGI_PASSPHRASE": "hunter2"}
    withheld = EnvironmentPolicy.withheld(parent)
    assert withheld == ["CORP_CA_HINT", "MAGI_PASSPHRASE"]
    assert "hunter2" not in " ".join(withheld)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows normalises environment keys")
def test_windows_path_reaches_the_child_whatever_its_case_in_the_registry():
    # The gate asked whether a `Path` (mixed case) entry would be withheld by
    # the exact-name allowlist. It cannot: on Windows ``os.environ`` upper-cases
    # every key, so the projection sees ``PATH`` regardless of how the variable
    # is spelled in the registry. Pinned against the REAL os.environ.
    child = EnvironmentPolicy.build(os.environ)
    assert "PATH" in child and child["PATH"] == os.environ["PATH"]


def test_the_env_test_list_equals_the_vault_closed_list():
    assert _API_KEY_NAMES == VAULT_KEY_NAMES


@pytest.mark.parametrize(
    "name",
    [
        "XDG_CONFIG_HOME",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
    ],
)
def test_every_git_config_variable_magi_rs_forwards_to_git_is_inherited(name):
    # magi-rs 0.27.0 hands these to every git call of a review so git applies the
    # operator's excludes. Withheld here, a file that only those excludes ignore
    # is reviewed and sent to the trio -- the 0.26 leak the release closed.
    built = EnvironmentPolicy.build({name: "value", "PATH": "/usr/bin"})
    assert built[name] == "value"


@pytest.mark.parametrize("index", [0, 1, 63])
def test_the_git_config_key_value_pairs_up_to_magi_rs_bound_are_inherited(index):
    parent = {
        f"GIT_CONFIG_KEY_{index}": "core.excludesFile",
        f"GIT_CONFIG_VALUE_{index}": "/home/op/ignore",
        "PATH": "/usr/bin",
    }
    built = EnvironmentPolicy.build(parent)
    assert built[f"GIT_CONFIG_KEY_{index}"] == "core.excludesFile"
    assert built[f"GIT_CONFIG_VALUE_{index}"] == "/home/op/ignore"


def test_the_git_config_pairs_are_enumerated_not_matched_by_prefix():
    # magi-rs reads at most 64 pairs (MAX_OPERATOR_GIT_CONFIG_ENTRIES); a count
    # above it fails its git calls, so a 65th pair has no reader. A prefix rule
    # would also let through spellings git never reads, and the other GIT_
    # variables -- GIT_DIR and GIT_SSH_COMMAND redirect what git touches or runs.
    parent = {
        "GIT_CONFIG_KEY_64": "x",
        "GIT_CONFIG_VALUE_64": "x",
        "GIT_CONFIG_KEY_00": "x",
        "GIT_CONFIG_KEY_A": "x",
        "GIT_DIR": "/elsewhere/.git",
        "GIT_SSH_COMMAND": "evil",
        "GIT_EXEC_PATH": "/tmp",
        "PATH": "/usr/bin",
    }
    assert set(EnvironmentPolicy.build(parent)) == {"PATH"}
