"""Repair the execution adapter and retain the revision in the agent archive."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from corsi.contracts.benchmark import AdapterError
from corsi.substrate.json_io import load_json_strict, write_json_atomic
from corsi.substrate.storage._archive_storage import read_regular

from agent import run_agent
from util import render_prompt, require


@dataclass(frozen=True)
class AdapterRevision:
    path: str
    sha256: str

    def verify(self) -> None:
        path = Path(self.path)
        data = read_regular(path.parent, path.name)
        require(sha256(data).hexdigest() == self.sha256, "Adapter content changed")


def current_adapter(directory: Path, original: AdapterRevision) -> AdapterRevision:
    try:
        data = read_regular(directory, "benchmark-adapter.json")
    except FileNotFoundError:
        return original
    return AdapterRevision(**load_json_strict(data))


def promote_adapter(directory: Path, revision: AdapterRevision) -> None:
    write_json_atomic(directory / "benchmark-adapter.json", asdict(revision))


def repair_adapter(chat_root: Path, failure: dict) -> AdapterRevision:
    session_id = str(uuid4())
    previous = AdapterRevision(**failure["adapter"])
    archive = chat_root / session_id
    archive.mkdir(parents=True, mode=0o700)
    path = archive / "failure.json"
    write_json_atomic(path, failure)
    prompt = render_prompt("benchmark_repair.md", adapter=previous.path, failure=path)
    with TemporaryDirectory() as temporary:
        workspace = Path(temporary)
        try:
            run_agent(workspace, prompt, chat_root=chat_root, role="benchmark_repair",
                      timeout=None, session_id=session_id)
            output = archive / "outputs" / "adapter.py"
            data = read_regular(output.parent, output.name)
            compile(data, str(output), "exec")
            digest = sha256(data).hexdigest()
            require(digest != previous.sha256, "Repair did not change the adapter")
        except (OSError, SyntaxError, ValueError) as error:
            raise AdapterError(f"Benchmark repair failed: {error}", retryable=True,
                               facts=dict(failure, repair_error=str(error))) from error
    return AdapterRevision(str(output), digest)
