# 发布流程规范

[English](release.md) | **简体中文**

## 版本命名

遵循语义化版本（SemVer）：`vMAJOR.MINOR.PATCH`

- **MAJOR**：不兼容的 API 变更
- **MINOR**：向后兼容的功能新增
- **PATCH**：向后兼容的 bug 修复

## 维护与 PyTorch 兼容性

维护者承诺自 HyperParallel 提交 PyTorch Ecosystem 申请之日起，至少持续支持和维护本项目 12 个月。
随着 PyTorch 发布新的稳定版，维护者将更新 HyperParallel，以支持最近两个 PyTorch 稳定版本。

每次发布 HyperParallel 时，在版本说明中列出已验证的 PyTorch 具体版本和硬件，并附上通过的 CI 运行记录。
尚待测试的组合标为“待验证”，并链接到相应的跟踪 Issue。

## 发布流程

### 1. 版本准备

```bash
# 确认所有待发布特性已合并到 master
git checkout master
git pull upstream master

# 确认版本号
# 版本号定义在 setup.py 或 __init__.py 中
```

### 2. 生成 Release Notes

```bash
# 分析自上一个 tag 到 HEAD 的变更
git log vPREV_TAG..HEAD --oneline
git diff vPREV_TAG..HEAD --stat
```

Release Notes 需包含：

- **全量特性列表**（首个正式版本需列出所有已实现特性）
- **增量变更**（标注上一个版本到当前版本的变更）
- **贡献者名单**
- **已合并 PR 列表**

- **已知限制**
- **升级指南**

### 3. 文档更新

每个版本发布前需同步更新：

| 文档类型 | 更新内容 |
|----------|----------|
| README.md / README.zh.md | 特性 checkbox 更新、新特性章节 |
| docs/guide/ | 新增特性使用指南、更新已有指南 |
| docs/api/ | 新增接口说明、更新已有接口参数 |
| docs/faq.md | 新增常见问题 |
| Release Notes | 生成版本变更记录 |

无语言后缀的文档默认使用英文；中文版本保留在同目录的 `.zh.md` 文件中，中英文需同步更新。

### 4. 打 Tag

```bash
git tag -a vX.Y.Z -m "HyperParallel vX.Y.Z release"
git push upstream vX.Y.Z
```

### 5. 构建 Wheel

在干净的工作区检出选定的提交或发布标签。为每个支持的 Python 和 Linux 架构组合准备独立的[构建环境](dev_environment.zh.md)。
当前覆盖 CPython 3.10、3.11、3.12 与 aarch64、x86_64。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
```

在这两种架构上，构建脚本使用 uv 在隔离环境中运行 auditwheel 和 patchelf。
原生扩展只编译一次，`dist/` 只接收本次构建的 `manylinux_2_34` wheel。
若二进制依赖更新的符号，请回到目标基线环境重新编译。每次构建前会清理该目录中旧的 HP 包和配套校验文件。

归档时为每个 wheel 生成同名的 `.sha256` 文件。手动归档可以在每个构建环境中执行以下命令。

```bash
(cd dist && for whl in hyper_parallel-*.whl; do sha256sum "$whl" > "$whl.sha256"; done)
```

构建脚本不上传文件。正式发布还需完成目标 glibc 基线验证、全量测试和人工评审。

### 6. 选择并审批 PyPI 发布包

干净工作区的构建会将完整提交号写入 `hyper_parallel/.commit_id`，并将项目描述中的仓库链接固定到这次提交。
将每个 wheel 和配套的校验文件按架构归档到同一次构建的 `unified/aarch64/` 或 `unified/x86_64/`。构建脚本不传输文件。

#### 一次性配置

1. 保护 `master` 上的工作流和检查脚本。配置 [GitHub 环境](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) `pypi`，指定必需的发布审批人，仅允许从 `master` 部署，并禁用管理员绕过审批。
2. 在 [PyPI 发布设置](https://pypi.org/manage/project/hyper-parallel/settings/publishing/) 中添加 GitHub Trusted Publisher。仓库填写 `mindspore-ai/hyper-parallel`，工作流填写 `publish-pypi.yml`，环境填写 `pypi`。无需配置 PyPI 令牌。

#### 手动发布

在官方仓库选择 **Actions → Publish selected wheels to PyPI → Run workflow**，运行分支选 `master`。
推送、打标签和合并均不会触发发布。首次预览保留默认勾选的 `dry_run`。

| 输入 | 填写方式 |
| --- | --- |
| `source_ref` | 40 位完整提交号或 `v版本号` 标签。解析出的提交须与构建目录和包内记录一致。 |
| `version` | wheel 中的新公开版本号，去掉 `v` 前缀。 |
| `build_url` | 从[构建归档](https://repo.mindspore.cn/mindspore/hyper-parallel/version/)复制所选构建的 `unified/` 目录完整地址。相对路径为 `YYYYMM/YYYYMMDD/<build>_<commit>_newest/unified/`，可省略 `_newest` 后缀。 |
| `wheels` | 用空格或逗号分隔准确的文件名，不含目录或通配符。一次选齐该版本计划发布的全部文件。 |

例如，以下是选择两个 CPython 3.11 文件的写法。请将 `VERSION` 替换为实际版本。

```text
hyper_parallel-VERSION-cp311-cp311-manylinux_2_34_aarch64.whl, hyper_parallel-VERSION-cp311-cp311-manylinux_2_34_x86_64.whl
```

1. 核对预览摘要与各平台测试结果。工作流逐个检查选中的 wheel 和配套的 `.sha256`，不重新构建或修改文件。
2. 重新发起一次运行并取消勾选 `dry_run`。审批 `pypi` 部署前，对照可信构建记录核对**本次运行**的提交号、文件名和 SHA-256。预览和重跑旧任务均不能发布。
3. 检查 **verify** 任务对公开文件集合、摘要、发布者、签名和离线安装的核验结果。[发布证明](https://docs.pypi.org/attestations/producing-attestations/)标识发布工作流，追溯源码提交还需要保留构建记录。

工作流会阻止向已有版本上传。如果上传中断，请先检查 PyPI 的实际文件。验证失败不会回滚已发布的文件。

### 7. 发布后验证

逐组件执行其声明的制品、导入和 ST 验证。需要激活 SDK/制品环境的组件必须先激活再启动测试。

- [ ] README 中英文版本章节一致、代码示例可运行
- [ ] 用户手册安装步骤在空环境可复现、特性文档代码示例与 examples/ 一致
- [ ] API 文档接口签名与源代码一致、参数描述与类型匹配
- [ ] Release Notes 变更分类准确、贡献者名单完整
- [ ] 所有文档 markdown lint 通过
- [ ] 交叉引用链接正确、术语一致
- [ ] wheel/PYTHONPATH 的组件验证和 clean-venv smoke 通过
- [ ] 所选组件的缺失依赖、环境未激活和 ABI 错误诊断符合各自契约
- [ ] 目标 glibc 基线检查通过

## 版本历史

| 版本 | 日期 | 说明 |
|------|------|------|
| v0.2.0 | — | 上一个发布版本 |
| v1.0.0 | 2026-06-30 | 首个正式版本，全量特性覆盖 |
