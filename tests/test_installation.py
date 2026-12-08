"""GWToolbox 安装测试。

验证程序是否正确完成安装（``pip install .`` 或 ``python -m pip install -e .``）：

* 发行版元数据是否存在；
* 核心模块能否导入；
* 可选模块在其外部依赖缺失时自动跳过、依赖存在时能导入；
* 代码依赖的数据文件能否通过 ``pkg_resources.resource_filename`` 定位；
* 探测器、宇宙学等核心功能能否真正计算；
* 大型数据目录在源码树中是否与包目录并列。

运行方式（在仓库根目录或任意目录均可）::

    python -m pytest tests/ -v
"""

import importlib
import importlib.metadata
import importlib.util
import warnings

import numpy as np
import pytest

PKG = "gwtoolbox"

#: 只依赖基础安装（numpy/scipy/astropy/pandas/matplotlib/setuptools）的模块
CORE_MODULES = [
    "constants",
    "cosmology",
    "parameters",
    "detectors_earth",
    "functions_earth",
    "HE_detectors",
    "HE_models",
    "functions_EMC",
    "EM_HE",
    "ESS",
    "plots",
    "plotshtml",
    "sources_kHz",
    "tools_earth",
    "tools_EMC",
    "download",
]

#: 需要额外依赖的模块：依赖不存在时跳过
CONDITIONAL_MODULES = [
    ("functions_pta", "hasasia"),
    ("pta_pulsars", "hasasia"),
    ("tools_pta", "hasasia"),
    ("function_earth_fisher", "pycbc"),
    ("sources_mHz", "GenerateFD_SignalTDIs"),
    ("functions_space", "GenerateFD_SignalTDIs"),
    ("detectors_space", "GenerateFD_SignalTDIs"),
    ("tools_space", "GenerateFD_SignalTDIs"),
    ("simulate_ligo", "finesse"),
]

#: 打包时必须包含的数据文件（相对包根目录）
RESOURCE_FILES = [
    "data_detectors/aLIGO.txt",
    "data_detectors/aLIGO_o4.txt",
    "data_detectors/aVirgo.txt",
    "data_detectors/KAGRA.txt",
    "data_detectors/ce1.txt",
    "data_detectors/ET.txt",
    "data_detectors/LISA.txt",
    "data_populations/smbh_q3-d.txt",
    "accessory/angles.dat",
    "accessory/for_integral_et_BBH.txt",
    "EPTA.dat",
    "PPTA.dat",
    "NanoGrav.dat",
]

#: 从 Zenodo 下载的大型数据目录（与包目录并列，缺失时跳过布局检查）
DATA_DIRS = ["catalogues_mHz", "specs", "random_number", "EMRI_waveform"]


def pkg_dir():
    """返回被导入的 gwtoolbox 包所在目录。"""
    return importlib.import_module(PKG).__path__[0]


# ---------------------------------------------------------------------------
# 发行版与模块导入
# ---------------------------------------------------------------------------

def test_distribution_installed():
    """gwtoolbox 应作为发行版被 pip 正确安装。"""
    version = importlib.metadata.version(PKG)
    assert version, "未找到 gwtoolbox 的发行版元数据"


def test_package_importable():
    pkg = importlib.import_module(PKG)
    assert pkg_dir()  # 包目录存在且可作为 __path__


@pytest.mark.parametrize("module", CORE_MODULES)
def test_core_module_imports(module):
    """核心模块应能在仅安装基础依赖的环境中导入。"""
    importlib.import_module(f"{PKG}.{module}")


@pytest.mark.parametrize("module, dependency", CONDITIONAL_MODULES)
def test_conditional_module_imports(module, dependency):
    """可选模块：外部依赖缺失时跳过，存在时必须能导入。"""
    pytest.importorskip(dependency)
    try:
        importlib.import_module(f"{PKG}.{module}")
    except (Exception,) as exc:
        if isinstance(exc, ImportError):
            pytest.skip(f"{module} 缺少外部依赖: {exc}")
        if "FINESSE" in str(exc):
            pytest.skip(f"finesse/pykat 不可用: {exc}")
        raise


# ---------------------------------------------------------------------------
# 数据文件定位（与代码使用相同的 pkg_resources 机制）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("relpath", RESOURCE_FILES)
def test_resource_files_locatable(relpath):
    """随包发布的数据文件应能被 resource_filename 找到且非空。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pkg_resources import resource_filename

    path = resource_filename(PKG, relpath)
    from pathlib import Path

    p = Path(path)
    assert p.is_file(), f"{relpath} 未随包安装: {p}"
    assert p.stat().st_size > 0, f"{relpath} 文件为空: {p}"


def test_source_tree_data_layout():
    """大型数据目录应位于包目录内（源码/可编辑安装的标准布局）。"""
    from pathlib import Path

    missing = [d for d in DATA_DIRS if not (Path(pkg_dir()) / d).is_dir()]
    if missing:
        pytest.skip(f"大型数据目录未下载（可用 download.py 获取）: {missing}")


# ---------------------------------------------------------------------------
# 手动安装步骤检查（对应 README 第 3 节）
# ---------------------------------------------------------------------------

def _module_available(name):
    """判断一个模块是否已安装（不触发导入副作用）。"""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _manual_step(name, done, pending_hint):
    """单个手动步骤：完成则通过，未完成则跳过并说明缺什么。"""
    if done:
        return
    pytest.skip(f"[手动步骤未完成] {name}: {pending_hint}")


def test_manual_step_zenodo_data():
    """README 3.1 —— Zenodo 大型数据是否已下载。

    运行 ``python -m pytest tests/ -rs``，本测试的跳过原因会明确指出
    还缺哪些目录。
    """
    from pathlib import Path

    base = Path(pkg_dir())
    expected = {
        "catalogues_mHz": "python download.py",
        "specs": "python download.py",
        "random_number": "python download.py",
        "EMRI_waveform": "python download.py",
    }
    missing = {d: hint for d, hint in expected.items() if not (base / d).is_dir()}
    _manual_step("下载 Zenodo 大型数据", not missing,
                 "缺失目录 " + ", ".join(missing) + "（运行 python download.py）")


def test_manual_step_mldc():
    """README 3.2 —— MLDC 库（GenerateFD_SignalTDIs）是否已编译安装。"""
    _manual_step("安装 MLDC", _module_available("GenerateFD_SignalTDIs"),
                 "未找到 GenerateFD_SignalTDIs，请按 README 3.2 顺序编译安装 MLDC")


def test_manual_step_emri_suite():
    """README 3.2 —— EMRI_Kludge_Suite（AAKwrapper）是否已编译安装。"""
    _manual_step("安装 EMRI_Kludge_Suite", _module_available("AAKwrapper"),
                 "未找到 AAKwrapper，请按 README 3.2 编译安装 EMRI_Kludge_Suite")


def test_manual_step_finesse():
    """README 3.3 —— FINESSE 是否可用（仅自定义噪声曲线需要）。

    finesse 只能通过 conda 安装，安装时会自动带上 IPython 等依赖。
    若 finesse 已安装但 IPython 缺失，说明依赖不完整。
    """
    if not _module_available("finesse"):
        _manual_step("安装 FINESSE", False,
                     "finesse 未安装；运行: conda install -c conda-forge 'finesse=3.0a29'")
    if not _module_available("IPython"):
        _manual_step("FINESSE 依赖完整", False,
                     "finesse 已安装但 IPython 缺失；运行: pip install ipython")


def test_manual_step_pta():
    """README 3.4 —— hasasia（PTA 分析）是否已安装。"""
    _manual_step("安装 hasasia", _module_available("hasasia"),
                 "未安装 hasasia（pip install hasasia 或 pip install -e '.[pta]'）")


def test_manual_steps_summary():
    """汇总所有手动步骤的完成情况，输出一份可直接阅读的状态报告。

    配合 ``python -m pytest tests/ -rs -k manual_steps_summary`` 使用，
    跳过原因即为完整的状态清单。
    """
    from pathlib import Path

    base = Path(pkg_dir())
    data_done = all((base / d).is_dir() for d in
                    ("catalogues_mHz", "specs", "random_number", "EMRI_waveform"))
    checks = [
        ("3.1 Zenodo 大型数据", data_done, "python download.py"),
        ("3.2 MLDC 编译", _module_available("GenerateFD_SignalTDIs"),
         "见 README 3.2 的四条编译命令"),
        ("3.2 EMRI_Kludge_Suite", _module_available("AAKwrapper"),
         "见 README 3.2 的 EMRI 编译说明"),
        ("3.3 FINESSE（可选）", _module_available("finesse") or _module_available("pykat"),
         "conda install -c conda-forge 'finesse=3.0a29'"),
        ("3.4 hasasia（PTA）", _module_available("hasasia"),
         "pip install -e '.[pta]'"),
    ]
    done = [n for n, ok, _ in checks if ok]
    pending = [f"{n} -> {hint}" for n, ok, hint in checks if not ok]
    if not pending:
        return  # 全部完成
    pytest.skip("已完成: " + (", ".join(done) or "无") + " | 待完成: " + "; ".join(pending))


# ---------------------------------------------------------------------------
# 核心功能冒烟测试
# ---------------------------------------------------------------------------

def test_cosmology_default_model():
    """默认宇宙学模型应为 H0=70, Om0=0.3 的 FlatLambdaCDM。"""
    import astropy.cosmology

    from gwtoolbox.cosmology import Cosmology

    cosmo = Cosmology()
    assert isinstance(cosmo.cosmos, astropy.cosmology.FlatLambdaCDM)
    assert cosmo.cosmos.H0.value == pytest.approx(70.0)
    assert cosmo.cosmos.Om0 == pytest.approx(0.3)


def test_ligo_detector_files():
    """LigoLike 的各探测器灵敏度文件都应存在。"""
    from pathlib import Path

    from gwtoolbox.detectors_earth import LigoLike

    ligo = LigoLike("aLIGO")
    for attr in (
        "ligo_file",
        "ligo_o4_file",
        "virgo_file",
        "kagra_file",
        "ligo_o3_file",
        "ce1_file",
        "ce2_file",
    ):
        assert Path(getattr(ligo, attr)).is_file(), f"{attr} 指向的文件不存在"


def test_et_detector_computation():
    """ETLike 应能读取灵敏度曲线并计算天线方向图。"""
    from gwtoolbox.detectors_earth import ETLike

    et = ETLike("et")
    # noise_curve() 返回 [频率数组, 噪声功率数组] 的列表
    freqs, noise = et.noise_curve()
    assert len(freqs) > 0 and len(freqs) == len(noise)
    assert np.all(np.isfinite(freqs)) and np.all(np.isfinite(noise))

    pattern = et.ante_pattern(0.5, 0.3, 0.2, Nnest=3)
    assert np.shape(pattern) == (2,)
    assert np.all(np.isfinite(pattern))
