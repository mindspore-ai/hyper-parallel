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

```bash
# 选择 CANN 环境
source /usr/local/Ascend/cann/set_env.sh
# 默认 Linux 构建在 dist/ 下生成 linux_<arch> wheel。
bash build.sh
```

构建 PyPI 候选包时，先检出选定的发布提交，按 CPython 版本（3.10、3.11、3.12）和 Linux 架构（x86_64、aarch64）分别准备独立的构建环境。
使用 glibc 2.34 基线，在[常规构建依赖](dev_environment.zh.md)的基础上安装以下额外工具。

```bash
python -m pip install auditwheel patchelf twine
bash build.sh --pypi
(cd build/pypi && sha256sum -c *.whl.sha256)
```

该模式复用原有的原生扩展编译和打包流程，再由 `auditwheel repair` 生成 `manylinux_2_34` wheel。
若二进制依赖更新的符号，请回到目标基线环境重新编译。
`auditwheel show` 和 `twine check --strict` 通过后，收集 `build/pypi/` 中的 wheel 和配套的 `.sha256` 文件。下次使用 `--pypi` 构建时会清理这两个文件。
该模式保留 `dist/` 原有内容，不上传文件。

正式发布由版本指定的 glibc 基线构建、全量用例和人工评审共同决定。

### 6. 发布后验证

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
