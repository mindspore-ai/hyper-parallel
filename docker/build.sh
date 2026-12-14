#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd.
set -euo pipefail

docker_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
registry=hyper-parallel
source_repo=https://github.com/mindspore-ai/hyper-parallel
mirror_repo=https://gitcode.com/mindspore/hyper-parallel.git

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
source_ref() {
    local branch=$1 revision=$2
    if [[ $branch ]]; then
        [[ -z $revision ]] || die 'Choose either a HyperParallel branch or a HyperParallel commit'
        command -v git >/dev/null || die 'Git is required to resolve a HyperParallel branch'
        [[ $branch != -* ]] && git check-ref-format "refs/heads/$branch" >/dev/null || die "Invalid HyperParallel branch: $branch"
        printf 'refs/heads/%s\n' "$branch"
    else
        [[ $revision =~ ^[0-9a-fA-F]{40}$ ]] || die 'HyperParallel commit must be a full 40-character Git SHA'
        printf '%s\n' "${revision,,}"
    fi
}

fetch_source() {
    local directory=$1 ref=$2 url
    local -a repos=("$source_repo.git")
    # An immutable commit can be checked against a mirror even when its branches lag upstream.
    if [[ $ref != refs/heads/* ]]; then repos+=("$mirror_repo"); fi
    command -v git >/dev/null || die 'Git is required to fetch HyperParallel source'
    git -C "$directory" init -q
    for url in "${repos[@]}"; do
        if GIT_TERMINAL_PROMPT=0 git -C "$directory" -c http.version=HTTP/1.1 \
            -c http.lowSpeedLimit=1 -c http.lowSpeedTime=30 fetch --quiet --no-tags --depth=1 "$url" "$ref"; then return; fi
    done
    die "Could not fetch $ref from ${repos[*]}"
}

# Resolve a moving branch once for both OS images. Read package metadata without running source on the host.
resolve_source() (
    local ref=$1 version=$2 directory revision
    directory=$(mktemp -d)
    trap 'rm -rf -- "$directory"' EXIT
    fetch_source "$directory" "$ref"
    revision=$(git -C "$directory" rev-parse --verify 'FETCH_HEAD^{commit}')
    [[ $ref == refs/heads/* || $revision == "$ref" ]] || die "Fetched $revision, expected $ref"
    if [[ -z $version ]]; then
        version=$(git -C "$directory" show "$revision:setup.py" | sed -nE "s/^[[:space:]]*version[[:space:]]*=[[:space:]]*['\"]([^'\"]+)['\"].*/\\1/p") || :
        [[ $version ]] || die 'Set --hyper-parallel-version to the wheel version for this source revision'
    fi
    printf '%s %s\n' "$revision" "$version"
)

checkout_source() {
    local branch=${HYPER_PARALLEL_BRANCH:-} commit=${HYPER_PARALLEL_COMMIT:-} ref revision
    if [[ -z $branch$commit ]]; then branch=${DEFAULT_HYPER_PARALLEL_BRANCH:?}; fi
    ref=$(source_ref "$branch" "$commit")
    fetch_source "$PWD" "$ref"
    revision=$(git rev-parse --verify 'FETCH_HEAD^{commit}')
    [[ $ref == refs/heads/* || $revision == "$ref" ]] || die "Fetched $revision, expected $ref"
    git checkout --quiet --detach "$revision"
    printf '%s\n' "$revision" > /tmp/hyper-parallel-revision
}

build_wheel() {
    local component python
    local -a options=()
    python=$(command -v python3)
    if [[ -f uv.lock ]]; then
        uv sync --frozen --python "$python" --only-group build
    else
        # Source revisions published before uv.lock used setuptools directly.
        uv venv --python "$python" .venv
        printf '%s\n' 'setuptools==80.9.0' 'wheel==0.45.1' 'pybind11==3.0.1' |
            uv pip sync --python .venv/bin/python -
    fi
    # Historical releases enable optional native components in their wheel build.
    for component in multicore shmem custom-ops; do
        if grep -Eq "^[[:blank:]]+--$component[[:blank:]]+(on[|]off|VALUE)[[:blank:]]" build.sh; then
            options+=("--$component" off)
        fi
    done
    PATH="$PWD/.venv/bin:$PATH" UV_NO_BUILD_ISOLATION=1 bash build.sh ${options[@]+"${options[@]}"}
    if [[ -f uv.lock ]]; then
        # The PTA base owns the framework and its transitive dependencies.
        uv export --frozen --no-default-groups --no-emit-project --prune torch --prune torch-npu \
            --output-file dist/runtime.txt >/dev/null
        # The standalone image also needs Pillow and may inherit SciPy.
        uv export --frozen --only-group test --no-hashes --no-annotate --no-header |
            awk '/^(pillow|scipy)==/' > dist/image-constraints.txt
    else
        printf '%s\n' 'Pillow==12.2.0' > dist/image-constraints.txt
    fi
}

prepare_framework() (
    local expected_pta=${TORCH_NPU_VERSION:-} installed_pta torch project python minor
    local expected_torch=${TORCH_VERSION:-${expected_pta%.post*}}
    if [[ $expected_pta && $expected_torch != "${expected_pta%.post*}" ]]; then
        die "PyTorch $expected_torch does not match TorchNPU $expected_pta"
    fi
    if ! installed_pta=$(python3 -I -c 'from importlib.metadata import version; print(version("torch-npu"))' 2>/dev/null); then
        [[ $expected_pta ]] || die 'Set TORCH_NPU_VERSION to assemble a PTA base from CANN'
        project=$(mktemp -d)
        trap 'rm -rf -- "$project"' EXIT
        python=$(command -v python3)
        minor=$("$python" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])')
        cat > "$project/pyproject.toml" <<EOF
[project]
name = "atlas-framework"
version = "0"
requires-python = "==$minor.*"
dependencies = ["torch==$expected_torch+cpu", "torch-npu==$expected_pta", "pyyaml", "numpy",
                "attrs>=23", "decorator>=5.1", "psutil>=5.9", "scipy>=1.7.3", "jinja2", "MarkupSafe"]
[tool.uv]
environments = ["sys_platform == 'linux' and platform_machine == '$(uname -m)'"]
[tool.uv.sources]
torch = { index = "pytorch-cpu" }
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
EOF
        UV_PROJECT_ENVIRONMENT=$("$python" -I -c 'import sys; print(sys.prefix)') \
            uv sync --project "$project" --python "$python" --inexact
        uv pip check --python "$python"
        installed_pta=$(python3 -I -c 'from importlib.metadata import version; print(version("torch-npu"))')
    fi
    [[ -z $expected_pta || $expected_pta == "$installed_pta" ]] ||
        die "Base provides torch_npu $installed_pta, requested $expected_pta"
    torch=$(python3 -I -c 'from importlib.metadata import version; print(version("torch").split("+")[0])' 2>/dev/null) ||
        die 'BASE_IMAGE must provide PyTorch'
    [[ -z $expected_torch || $expected_torch == "$torch" ]] ||
        die "Base provides PyTorch $torch, requested $expected_torch"
)

install_runtime() {
    local python=/opt/hyper-parallel/bin/python actual
    local -a requirements=(image.txt) compile_options=()
    cd /tmp/hyper-parallel-wheel
    uv venv --system-site-packages --python "$(command -v python3)" /opt/hyper-parallel
    printf '%s\n' "$PWD"/hyper_parallel-*.whl Pillow > runtime.in
    if python3 -I -c 'from importlib.metadata import version; version("scipy")' 2>/dev/null; then
        echo scipy >> runtime.in
    fi
    if [[ -f runtime.txt ]]; then
        requirements+=(runtime.txt)
        compile_options+=(--no-deps)
    else
        # Older commits have only wheel metadata. Resolve it for the base interpreter.
        printf '%s\n' torch torch-npu > framework.txt
        compile_options+=(--excludes framework.txt)
    fi
    uv pip compile --python "$python" "${compile_options[@]}" -c image-constraints.txt runtime.in -o image.txt >/dev/null
    uv pip sync --python "$python" "${requirements[@]}"
    # Check the distributions visible to the application, including the inherited PTA site-packages.
    "$python" -I - <<'PY'
from importlib.metadata import distributions
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

installed = {}
for dist in distributions():
    installed.setdefault(canonicalize_name(dist.metadata["Name"]), dist)

errors = []
for dist in installed.values():
    for requirement in map(Requirement, dist.requires or ()):
        if requirement.marker and not requirement.marker.evaluate():
            continue
        dependency = installed.get(canonicalize_name(requirement.name))
        if dependency is None or not requirement.specifier.contains(dependency.version, prereleases=True):
            found = dependency.version if dependency else "missing"
            errors.append(f"{dist.metadata['Name']} requires {requirement}, found {found}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked {len(installed)} distributions, including the PTA base")
PY
    actual=$("$python" -I -c 'from importlib.metadata import version; print(version("hyper-parallel"))')
    [[ $actual == "${HYPER_PARALLEL_VERSION:-$actual}" ]] || die "Wheel version $actual differs from $HYPER_PARALLEL_VERSION"
}

case ${1:-} in
    _checkout-source) checkout_source; exit ;;
    _prepare_framework) prepare_framework; exit ;;
    _build-wheel) build_wheel; exit ;;
    _install-runtime) install_runtime; exit ;;
esac

usage() {
    cat <<'HELP'
Usage: bash docker/build.sh --npu-type PRODUCT [options]
  -t, --npu-type, -c, --chip  a2 (910b), a3 or a5 (950); required for builds
  -o, --os OS                 ubuntu22.04 or openeuler24.03 (default: both)
  -a, --arch ARCH             arm64/aarch64 or amd64/x86_64 (default: host)
      --python-version X.Y    Select Python 3.10, 3.11 or 3.12
      --hyper-parallel-branch NAME  Build from an official HyperParallel branch (default: master)
      --hyper-parallel-commit SHA  Build from a full 40-character commit instead of a branch
      --hyper-parallel-version V   Expected wheel version (custom source: read setup.py by default)
      --cann-version V        Select CANN 9.2.0 (default) or 9.1.0
      --torch-version V       Select a PyTorch release in that CANN matrix
      --torch-npu-version V   Exact TorchNPU package version (alias: --pta-version)
      --network MODE          Docker build network, e.g. host (default: Docker's build network)
      --print-command         Print the resolved native docker build command for each target
      --no-cache              Build without Docker's layer cache
      --tags                  Print matching image names
      --push                  Publish both OS images built from the pinned release source
      --docs | --check        Update or verify the overviews and supported tags in docker/
      --export DIR            Export the recipe, tag catalog and bilingual overviews
  -h, --help                  Show this help
HELP
}

# One record per Linux architecture. Product aliases stay independent of the registry's tag spelling.
add_target() {
    local chip=$1 os=$2 python=$3 cann=$4 pta=$5 base=$6 product arch tag
    case $chip in
        910b) product=a2 ;;
        a3) product=a3 ;;
        950) product=a5 ;;
        *) die "Unknown Atlas chip $chip" ;;
    esac
    tag="v${package_version//+/_}-cann$cann-torch_npu$pta-$chip-$os-py$python"
    for arch in arm64 amd64; do
        images+=("$product $chip $os $python $arch $cann $pta $base $tag-$arch-g${source_revision:0:12}")
    done
}

read_base_targets() {
    local ascendhub=$1 default_tag=$2
    local default_chip default_os default_available=''
    local cann pta_python chip_list pta_list extra_pythons chip pta os python suffix pta_tag base
    local -a chips ptas pythons

    IFS=- read -r default_pta default_cann default_chip default_os default_python <<< "$default_tag"
    [[ $default_pta && $default_cann == cann* && $default_chip && $default_os && $default_python == py3.* ]] ||
        die "Invalid DEFAULT_PTA_TAG: $default_tag"
    default_cann=${default_cann#cann}
    default_python=${default_python#py}
    default_base="$ascendhub/torch-npu:$default_tag"

    # Columns: CANN release, published PTA Python, chips, TorchNPU versions, extra Python ABIs.
    while read -r cann pta_python chip_list pta_list extra_pythons; do
        IFS=, read -ra chips <<< "$chip_list"
        IFS=, read -ra ptas <<< "$pta_list"
        IFS=, read -ra pythons <<< "$pta_python${extra_pythons:+,$extra_pythons}"
        preferred_pta[$cann]=${ptas[0]}
        for pta in "${ptas[@]}"; do
            base_python[$pta]=$pta_python
            pta_tag="$pta-cann$cann"
            for chip in "${chips[@]}"; do
                for os in ubuntu22.04 openeuler24.03; do
                    for python in "${pythons[@]}"; do
                        suffix="$chip-$os-py$python"
                        if [[ $python == "$pta_python" ]]; then
                            base="$ascendhub/torch-npu:$pta_tag-$suffix"
                        else
                            base="$ascendhub/cann:$cann-$suffix"
                        fi
                        [[ $base != "$default_base" ]] || default_available=1
                        add_target "$chip" "$os" "$python" "$cann" "$pta" "$base"
                    done
                done
            done
        done
    done <<'STACKS'
9.2.0 3.12 910b,a3,950 2.9.0.post9,2.7.1.post11,2.10.0.post7,2.11.0.post3,2.12.0.post3,2.13.0,2.14.0 3.10,3.11
9.1.0 3.12 910b,a3,950 2.9.0.post8,2.7.1.post10,2.10.0.post6,2.11.0.post2,2.12.0.post2 3.10,3.11
STACKS
    [[ $default_available ]] || die "DEFAULT_PTA_TAG is outside the supported matrix: $default_tag"
    preferred_pta[$default_cann]=$default_pta
}

read_recipe() {
    local directive assignment key value branch=$source_branch ref resolved
    local -A args=()
    while read -r directive assignment _; do
        [[ $directive != FROM ]] || break
        [[ $directive == ARG && $assignment == *=* ]] || continue
        key=${assignment%%=*}
        value=${assignment#*=}
        args[$key]=${value%$'\r'}
    done < "$docker_dir/Dockerfile"
    default_branch=${args[DEFAULT_HYPER_PARALLEL_BRANCH]:?missing DEFAULT_HYPER_PARALLEL_BRANCH}
    package_version=${version_override:-${args[RELEASE_HYPER_PARALLEL_VERSION]:?missing RELEASE_HYPER_PARALLEL_VERSION}}
    source_revision=${args[RELEASE_HYPER_PARALLEL_COMMIT]:?missing RELEASE_HYPER_PARALLEL_COMMIT}
    case $mode in
        build|tags|print-command)
            if [[ -z $branch$source_commit ]]; then
                branch=$default_branch
            fi ;;
    esac
    if [[ $branch || $source_commit ]]; then
        ref=$(source_ref "$branch" "$source_commit")
        if [[ $ref != "$source_revision" ]]; then
            if [[ $ref == refs/heads/* || -z $version_override ]]; then
                resolved=$(resolve_source "$ref" "$version_override")
                source_revision=${resolved%% *}
                package_version=${resolved#* }
            else
                source_revision=$ref
            fi
        fi
    fi
    [[ $source_revision =~ ^[0-9a-f]{40}$ ]] || die 'HyperParallel source revision must be a full Git commit'
    [[ $package_version =~ ^[0-9][0-9a-zA-Z.+_-]*$ ]] || die "Invalid HyperParallel package version: $package_version"
    read_base_targets "${args[ASCENDHUB]:?missing ASCENDHUB}" "${args[DEFAULT_PTA_TAG]:?missing DEFAULT_PTA_TAG}"
}

render_overview() {
    local template=$1 per_image=$2 zh=0 docs_ref=$default_branch
    # Pin the tag catalog to the commit that publishes this matrix, independently of the wheel source.
    local catalog_ref=9bf8235ca2c5f9a8410dc418e8786875865e45d3
    shift 2
    if ((per_image)); then docs_ref=$source_revision; fi
    [[ $template != *.zh.md ]] || zh=1
    awk -v zh="$zh" -v per_image="$per_image" -v default_cann="$default_cann" \
        -v default_py="$default_python" -v default_pta="$default_pta" -v repo="$source_repo" \
        -v default_base="$default_base" -v catalog_ref="$catalog_ref" \
        -v registry="$registry" -v rev="$docs_ref" '
        function add(values, field, key, item) {
            if (!indexed[key, item, field]++) values[key] = values[key] (values[key] ? ", " : "") item
        }
        NR == FNR {
            key = $6 SUBSEP $7
            if (!(key in stacks)) {
                order[++n] = key
                torch = $7; sub(/\.post[0-9]+$/, "", torch)
                stacks[key] = sprintf("| %s | %s | %s | ", $6, torch, $7)
            }
            py[key, $4] = 1
            minor=$4; sub(/^3\./, "", minor)
            if (minor+0 > max_minor) max_minor=minor+0
            add(systems, "os", key, $3)
            add(chips, "chip", key, $2)
            if (per_image || ($6 == default_cann && $7 == default_pta && $4 == default_py)) {
                tags[++tag_count] = $9
                published_pta[tag_count] = ($8 ~ /\/torch-npu:/)
            }
            if (FNR == 1 || ($8 == default_base && $5 == "arm64")) {
                chip=$2; os=$3; python=$4; arch=$5; cann=$6; pta=$7; tag=$9
            }
            next
        }
        { sub(/\r$/, "") }
        /^<!-- BEGIN generated / {
            if (section || seen_section[$0]++) exit 1
            section = $0; sub(/^<!-- BEGIN generated /, "", section); sub(/ -->$/, "", section)
            print; print ""
            if (section == "support matrix") {
                print zh ? "| CANN | PyTorch | torch_npu (PTA) | Python | 操作系统 | 芯片 |" : "| CANN | PyTorch | torch_npu (PTA) | Python | OS | Chips |"
                print "| --- | --- | --- | --- | --- | --- |"
                for (i=1; i<=n; i++) {
                    key=order[i]; versions=""
                    for (minor=0; minor<=max_minor; minor++) {
                        v="3." minor
                        if (py[key, v]) versions=versions (versions ? ", " : "") v
                    }
                    print stacks[key] versions " | " systems[key] " | " chips[key] " |"
                }
                print ""
                if (!per_image) {
                    printf (zh ? "脚本默认使用 CANN %s、Python %s 和 PTA %s。" : "The script defaults to CANN %s, Python %s and PTA %s."), default_cann, default_py, default_pta
                    printf " [%s](%s/blob/%s/uv.lock)\n\n", (zh ? "HyperParallel 依赖锁文件" : "HyperParallel dependency lockfile"), repo, rev
                }
                printf "[hyper-parallel-training]: %s/blob/%s/examples/training_demo/%s\n", repo, rev, \
                    (zh ? "deepseek_v41/deepseek_v41_quick_start.md" : "README.md")
            } else if (section == "image tags") {
                if (per_image) {
                    print zh ? "### 此镜像的 Tag" : "### This Image Tag"
                } else {
                    printf (zh ? "### CANN %s 默认软件栈的 Tags\n" : "### Default Stack Tags for CANN %s\n"), default_cann
                }
                print ""
                print zh ? "| Tag | Dockerfile | 镜像内容 |" : "| Tag | Dockerfile | Image contents |"
                print "| --- | --- | --- |"
                for (i=1; i<=tag_count; i++) {
                    if (published_pta[i]) {
                        contents = zh ? "官方 PTA 基座与 HyperParallel" : "Official PTA base and HyperParallel"
                    } else {
                        contents = zh ? "CANN 基座、框架 wheel 与 HyperParallel" : "CANN base, framework wheels and HyperParallel"
                    }
                    printf "| `%s` | [Dockerfile][dockerfile] | %s |\n", tags[i], contents
                }
                printf "\n[supported-tags]: %s/blob/%s/docker/supported_tags.md\n", repo, catalog_ref
            } else if (section == "build example") {
                print "```bash"
                if (per_image) {
                    printf "bash docker/build.sh -t %s -o %s -a %s --cann-version %s --python-version %s --pta-version %s --hyper-parallel-commit %s\n", chip, os, arch, cann, python, pta, rev
                    print "IMAGE=" registry ":" tag
                } else {
                    printf "bash docker/build.sh -t %s -o %s\n", chip, os
                }
                print "```"
            } else exit 1
            next
        }
        /^<!-- END generated / {
            if ($0 != "<!-- END generated " section " -->") exit 1
            print ""; print; section=""; next
        }
        !section { print }
        END { if (section || length(seen_section) != 3) exit 1 }
    ' <(printf '%s\n' "$@") "$template"
}

render_supported_tags() {
    local image cann base tag contents current_cann=''
    printf '# Supported Tags\n\n'
    printf '<!-- Generated by docker/build.sh --docs. -->\n\n'
    printf 'This catalog lists all %s local build tags for HyperParallel %s at source commit `%s`.\n' \
        "${#images[@]}" "$package_version" "$source_revision"
    printf 'Use `%s:<tag>` to run an image. Each tag identifies a single CPU architecture.\n' "$registry"
    printf 'Pass the commit above through `--hyper-parallel-commit` to reproduce these tags.\n'
    printf 'To resolve the tag for your selected options and the current `%s`, run the build script with `--tags`.\n' "$default_branch"
    printf '[Build and run instructions][overview]\n'
    for image in "${images[@]}"; do
        read -r _ _ _ _ _ cann _ base tag <<< "$image"
        if [[ $cann != "$current_cann" ]]; then
            printf '\n## CANN %s\n\n' "$cann"
            printf '| Tag | Dockerfile | Image contents |\n| --- | --- | --- |\n'
            current_cann=$cann
        fi
        contents='Official PTA base and HyperParallel'
        if [[ $base != */torch-npu:* ]]; then
            contents='CANN base, framework wheels and HyperParallel'
        fi
        printf '| `%s` | [Dockerfile][dockerfile] | %s |\n' "$tag" "$contents"
    done
    printf '\n[dockerfile]: %s/blob/master/docker/Dockerfile\n' "$source_repo"
    printf '[overview]: %s/blob/master/docker/OVERVIEW.md\n' "$source_repo"
}

generate_pages() (
    local action=$1 directory=${2:-} name image tag tmp parent
    local -a overviews=(OVERVIEW.md OVERVIEW.zh.md)
    if [[ $action == export ]]; then
        directory=$(realpath -m -- "$directory")
        parent=$(dirname -- "$directory")
        mkdir -p -- "$parent"
        tmp=$(mktemp -d -- "$parent/.hyperparallel-export.XXXXXX")
    else
        tmp=$(mktemp -d)
    fi
    trap 'rm -rf -- "$tmp"' EXIT

    if [[ $action == export ]]; then
        cp -- "$docker_dir/Dockerfile" "$docker_dir/build.sh" "$tmp/"
    fi
    for name in "${overviews[@]}"; do
        render_overview "$docker_dir/$name" 0 "${images[@]}" > "$tmp/$name" || die "Invalid generated sections in $name"
    done
    render_supported_tags > "$tmp/supported_tags.md"
    for name in "${overviews[@]}" supported_tags.md; do
        case $action in
            check) diff -u --strip-trailing-cr "$docker_dir/$name" "$tmp/$name" || die "Refresh $name with --docs" ;;
            docs) cmp -s "$tmp/$name" "$docker_dir/$name" || cp -- "$tmp/$name" "$docker_dir/$name" ;;
            export)
                [[ $name != supported_tags.md ]] || continue
                for image in "${images[@]}"; do
                    tag=${image##* }
                    mkdir -p -- "$tmp/$tag"
                    render_overview "$docker_dir/$name" 1 "$image" > "$tmp/$tag/$name" || die "Could not render $tag"
                done ;;
        esac
    done
    if [[ $action == export ]] && ! mv -T -- "$tmp" "$directory" 2>/dev/null; then
        [[ -d $directory ]] && diff -qr -- "$tmp" "$directory" >/dev/null && exit 0
        die 'Export to a new or empty directory to preserve its existing files'
    fi
)

mode=build
npu=''
target_os=''
target_arch=$(uname -m)
python_version=''
pta_version=''
torch_version=''
cann_version=''
source_branch=''
source_commit=''
version_override=''
build_flags=()
export_dir=''
while (($#)); do
    option=$1
    shift
    if [[ $option == --*=* ]]; then
        set -- "${option#*=}" "$@"
        option=${option%%=*}
    fi
    case $option in
        -h|--help) usage; exit 0 ;;
        -t|--npu-type|-c|--chip) npu=${1:?"$option needs a product"}; shift ;;
        -o|--os) target_os=${1:?"$option needs an OS"}; shift ;;
        -a|--arch) target_arch=${1:?"$option needs an architecture"}; shift ;;
        --python-version) python_version=${1:?"$option needs a Python version"}; shift ;;
        --hyper-parallel-branch) source_branch=${1:?"$option needs a branch"}; shift ;;
        --hyper-parallel-commit) source_commit=${1:?"$option needs a full commit SHA"}; shift ;;
        --hyper-parallel-version) version_override=${1:?"$option needs a package version"}; shift ;;
        --cann-version) cann_version=${1:?"$option needs a CANN version"}; shift ;;
        --network) build_flags+=(--network "${1:?"$option needs a Docker build network"}"); shift ;;
        --torch-version) torch_version=${1:?"$option needs a PyTorch version"}; shift ;;
        --torch-npu-version|--pta-version) pta_version=${1:?"$option needs a PTA version"}; shift ;;
        --no-cache) build_flags+=(--no-cache) ;;
        --tags|--print-command|--push|--docs|--check|--export)
            [[ $mode == build ]] || die 'Choose one operation'
            mode=${option#--}
            if [[ $mode == export ]]; then export_dir=${1:?'--export needs a directory'}; shift; fi ;;
        *) die "Unknown option: $option (see --help)" ;;
    esac
done

images=()
default_python=''
default_pta=''
default_cann=''
declare -A base_python=() preferred_pta=()
case $mode in
    docs|check|export|push)
        [[ -z $source_branch$source_commit$version_override ]] ||
            die 'Release documentation and publication use the pinned HyperParallel source' ;;
esac
read_recipe
case $mode in docs|check|export) generate_pages "$mode" "$export_dir"; exit ;; esac
[[ $mode == tags || $npu ]] || die 'Select an Atlas product with --npu-type'
[[ $mode != push || -z $target_os ]] || die '--push publishes both operating systems; omit --os'
case $target_arch in
    aarch64|arm64) target_arch=arm64 ;;
    x86_64|amd64) target_arch=amd64 ;;
    *) die "Unsupported CPU architecture: $target_arch" ;;
esac
npu=${npu,,}
if [[ -z $cann_version && -z $pta_version ]]; then cann_version=$default_cann; fi
if [[ $cann_version && ! ${preferred_pta[$cann_version]:-} ]]; then die "Unknown CANN release: $cann_version"; fi
if [[ -z $pta_version && -z $torch_version ]]; then pta_version=${preferred_pta[$cann_version]}; fi
if [[ -z $python_version ]]; then
    preferred=${pta_version:-${preferred_pta[$cann_version]}}
    python_version=${base_python[$preferred]:-$default_python}
fi
selected=()
declare -A systems=()
for image in "${images[@]}"; do
    read -r product chip os python arch cann pta _ <<< "$image"
    [[ -z $npu || $npu == "$product" || $npu == "$chip" ]] || continue
    [[ $arch == "$target_arch" && ( -z $target_os || $os == "$target_os" ) ]] || continue
    [[ $python == "$python_version" && ( -z $cann_version || $cann == "$cann_version" ) ]] || continue
    [[ -z $pta_version || $pta == "$pta_version" ]] || continue
    [[ -z $torch_version || ${pta%.post*} == "$torch_version" ]] || continue
    selected+=("$image")
    systems[${os%%[0-9]*}]=1
done
(( ${#selected[@]} )) || die "No build target for product=${npu:-any}, CANN=${cann_version:-any}, Python=${python_version:-any}, PyTorch=${torch_version:-default}, PTA=${pta_version:-default}, OS=${target_os:-both}, CPU=$target_arch"
if [[ $mode == push ]]; then
    registry=quay.io/hyper-parallel/hyper-parallel-npu
    [[ ${systems[ubuntu]:-} && ${systems[openeuler]:-} ]] || die 'Publication requires Ubuntu and openEuler'
    bash "$docker_dir/build.sh" --check
fi
platform_flags=(--platform "linux/$target_arch")
if [[ $mode != tags ]] && command -v docker >/dev/null; then
    # Old engines can build natively but gate --platform behind experimental features.
    engine=$(docker version --format '{{.Server.APIVersion}} {{.Server.Arch}}' 2>/dev/null) || engine=''
    if [[ $engine =~ ^1\.([0-9]+)[[:space:]]+(arm64|amd64)$ && ${BASH_REMATCH[1]} -lt 40 ]]; then
        if [[ ${BASH_REMATCH[2]} == "$target_arch" ]]; then
            platform_flags=()
        elif [[ $mode != print-command ]]; then
            die "This Docker engine only supports native ${BASH_REMATCH[2]} builds"
        fi
    fi
fi
for image in "${selected[@]}"; do
    read -r _ _ _ python arch cann pta base tag <<< "$image"
    if [[ $mode == tags ]]; then
        printf '%s:%s\n' "$registry" "$tag"
    else
        command=(docker build ${platform_flags[@]+"${platform_flags[@]}"} ${build_flags[@]+"${build_flags[@]}"}
            --build-arg "BASE_IMAGE=$base" --build-arg "CANN_VERSION=$cann" --build-arg "PYTHON_VERSION=$python"
            --build-arg "TORCH_VERSION=${pta%.post*}" --build-arg "TORCH_NPU_VERSION=$pta"
            --build-arg "HYPER_PARALLEL_COMMIT=$source_revision" --build-arg "HYPER_PARALLEL_VERSION=$package_version"
            -f "$docker_dir/Dockerfile" -t "$registry:$tag" "$docker_dir")
        if [[ $mode == print-command ]]; then
            printf '%q' "${command[0]}"; printf ' %q' "${command[@]:1}"; printf '\n'
        else
            "${command[@]}"
            printf 'IMAGE=%s:%s\n' "$registry" "$tag"
        fi
    fi
done
if [[ $mode == push ]]; then
    for image in "${selected[@]}"; do docker push "$registry:${image##* }"; done
fi
