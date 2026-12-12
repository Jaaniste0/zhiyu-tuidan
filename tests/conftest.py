"""
pytest 夹具。

四件事必须在导入 app 之前定下来：

1. SECRET_KEY —— 否则 core/settings.py 会在项目根目录生成一个 .secret_key，
   跑一次测试就在工作区留下一个文件。
2. LLM_ON=0 —— 端到端测试不该依赖外网。润色层的闸门逻辑由 tests/eval.py
   第 9 节离线验过，这里测的是接口与权限。
3. 独立的 staff.db —— 测试会新建/删除员工，不能动 data/staff.db 里那三个
   演示账号（答辩演示还要用）。
4. 独立的数据集库 —— 上传接口现在会落库（core/store），测试若不隔离，
   跑一遍 pytest 就会把 data/dataset.db 换成测试里的三行 CSV，
   下次启动服务看到的是测试数据。
"""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("SECRET_KEY", "test-only-secret-key-please-do-not-use-32")
os.environ["LLM_ON"] = "0"
os.environ.setdefault("ZY_LOG_LEVEL", "WARNING")

# 存储后端也要隔离。必须在第一次 get_store() 之前设好——store 的工厂在
# 调用时才读 ZY_DB_PATH，所以这里设完就生效。
_DB_TMP = tempfile.mkdtemp(prefix="zyt-store-")
os.environ["ZY_DB_PATH"] = os.path.join(_DB_TMP, "dataset.db")
os.environ.setdefault("ZY_STORAGE", "sqlite")
# 上传前备份也要隔离：上传用例会反复替换数据集，不隔离的话每跑一次 pytest
# 就在真实的 data/backup/ 里多几份快照，还会把开发者自己备份的挤掉（prune 只留 20 份）。
os.environ["ZY_BACKUP_DIR"] = os.path.join(_DB_TMP, "backup")
# 记忆库同理：跑一遍 pytest 不该在真实 data/memory.db 里留下 laoban 的几句测试记忆
os.environ["ZY_MEMORY_DB"] = os.path.join(_DB_TMP, "memory.db")

import pytest  # noqa: E402

from core import security, staff as staff_mod, store as store_mod  # noqa: E402


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    """整个会话共用一份装载好的数据集（装载一次 0.6 s，不必每个用例重来）。"""
    db_dir = tmp_path_factory.mktemp("staffdb")
    staff_mod.DB = str(db_dir / "staff.db")
    staff_mod.init()

    import app as app_mod  # noqa: E402  (放在环境变量之后)

    # 每个会话从「库是空的」开始，走演示集那条路，与线上首次启动一致
    store_mod.get_store().clear()
    app_mod.STATE.load()
    app_mod.app.config.update(TESTING=True)
    return app_mod.app.test_client()


@pytest.fixture(autouse=True)
def _reset_throttle():
    """限流是模块级单例，用例之间必须清干净，否则第 9 个用例莫名 429。"""
    security.THROTTLE._hit.clear()
    security.THROTTLE._locked.clear()
    yield
    security.THROTTLE._hit.clear()
    security.THROTTLE._locked.clear()


@pytest.fixture
def login(client):
    def _login(username="laoban", password="123456", role=None):
        return client.post("/api/login", json={
            "username": username, "password": password,
            **({"role": role} if role else {}),
        })
    return _login


@pytest.fixture
def owner(client, login):
    login("laoban")
    yield client
    client.post("/api/logout")


@pytest.fixture
def ops(client, login):
    login("yunying")
    yield client
    client.post("/api/logout")


@pytest.fixture
def kefu(client, login):
    login("kefu")
    yield client
    client.post("/api/logout")
