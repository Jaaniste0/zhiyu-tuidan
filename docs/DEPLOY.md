# 部署指南（阿里云 ECS）

这份文档解决两件事：**怎么把服务跑在一台阿里云 ECS 上**，以及**以后要换成 RDS / OSS / 百炼时，改哪里**。

先说清楚边界，免得照着文档踩空：

- 下面「实测」的数字来自本仓库 `tools/` 与本机跑出来的结果（Python 3.12 / Windows / SSD），阿里云 ECS 上会有出入，但量级不会差一个数量级。
- 第 4 节讲的是**预留的扩展点**，不是「已经跑通过」的方案。换 RDS 需要你自己写一个 `ReviewStore` 实现——接口、注册方式、注意事项都给了，代码没有随仓库附上，是因为没在生产库上验过的东西不应该假装它能用。
- 默认形态是**单机 + SQLite**。这是刻意的选择，理由见 1.1。

---

## 1. 部署形态：先想清楚要几台机器

### 1.1 默认：一台 ECS + 一个 SQLite 文件

适用：一个商家一套数据、并发几十个人、日增量几万行。

为什么不上来就 RDS：这套服务的数据是**一次导入、多次查询**的形态（商家每周导一次订单表，然后反复问问题），写压力几乎为零。SQLite 在只读为主的负载下，按周期聚合是毫秒级，全表读 5 万行 0.7 秒；而 RDS 多出来的是「一个要连、要备份、要续费、要处理连接池的进程」。

**什么时候该换（不要等到出事才换）：**

| 信号 | 说明 |
|---|---|
| 需要两台以上应用服务器 | SQLite 连文件都共享不了，必须换 RDS（第 4.1 节） |
| 单份数据超过 300 万行 | 全表读会到 30 秒级，装载时间不可接受 |
| 需要多个商家共用一套服务 | 现在的表没有租户列，这是**数据模型变更**，不是换个后端能解决的 |

### 1.2 建议的机器规格

| 场景 | 规格 | 说明 |
|---|---|---|
| 演示 / 答辩 | 2 核 4G，40G 云盘 | 够用，注意 4G 是下限（pandas + matplotlib 峰值约 1.2G） |
| 单商家生产 | 2 核 4G ~ 4 核 8G | 50 万行以内都在这档 |
| 多商家（需先改数据模型） | 4 核 8G 起 + RDS | 见 4.1 |

---

## 2. 从零跑起来（约 15 分钟）

### 2.1 系统与目录

```bash
# Alibaba Cloud Linux 3 / CentOS 8 均可
sudo dnf install -y python3.11 python3.11-devel gcc nginx git sqlite
# Ubuntu 用：apt install -y python3.11 python3.11-venv gcc nginx git sqlite3

sudo useradd -r -m -s /bin/bash zyt
sudo mkdir -p /opt/zhiyu-tuidan
sudo chown -R zyt:zyt /opt/zhiyu-tuidan
```

把代码放到 `/opt/zhiyu-tuidan`（`git clone` 或 `scp` 打包后的 zip 都行）。

### 2.2 装依赖

```bash
sudo -u zyt bash
cd /opt/zhiyu-tuidan
python3.11 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -r requirements.txt
```

> `requirements.txt` 里已经有 `waitress`。`scikit-learn` / `matplotlib` 在 2 核机上编译可能要几分钟，装不上就先用 `pip install --only-binary :all:` 找现成 wheel。

### 2.3 配置

```bash
cd /opt/zhiyu-tuidan
cp .env.example .env
chmod 600 .env        # 里面有 SECRET_KEY 和大模型 key
vi .env
```

生产环境至少要改这几行：

```ini
ZY_ENV=prod
SECRET_KEY=<用 openssl rand -base64 48 生成，别留空>
ZY_COOKIE_SECURE=1                 # 前提：已经挂上 HTTPS
ZY_TRUST_PROXY=1                   # 前提：前面挂了 nginx，否则限流会认错 IP
ZY_ALLOWED_ORIGINS=                # 同源部署留空
ZY_STORAGE=sqlite
ZY_DB_PATH=/opt/zhiyu-tuidan/data/dataset.db
LLM_API_KEY=<你的 key>
```

> `SECRET_KEY` 留空时程序会在项目根目录生成 `.secret_key` 并复用；**多台机器部署时必须显式指定同一个值**，否则各机器的会话互不认。

### 2.4 先用前台跑一次，确认能起来

```bash
sudo -u zyt bash -c 'cd /opt/zhiyu-tuidan && .venv/bin/python -m waitress --listen=127.0.0.1:5180 wsgi:app'
```

看到 `生产入口就绪 · 装载 xxx ms` 就说明数据集已装载。另开一个终端：

```bash
curl -s http://127.0.0.1:5180/healthz | python3 -m json.tool
```

返回里重点看三个字段：

- `data.storage.backend` —— 应该是 `sqlite`，并且 `data.storage.rows` 和 `data.rows` 一致，说明库里有数据。
- `data.storage.ready` —— `false` 表示库是空的，此时服务会用**演示集**启动（这是设计如此，不是故障）。
- `data.load_ms` —— 装载耗时，超过 3000 就要考虑换 RDS 了（见第 5 节）。

### 2.5 systemd

`/etc/systemd/system/zhiyu-tuidan.service`：

```ini
[Unit]
Description=Zhiyu Tuidan (merchant console)
After=network.target

[Service]
Type=simple
User=zyt
Group=zyt
WorkingDirectory=/opt/zhiyu-tuidan
EnvironmentFile=/opt/zhiyu-tuidan/.env
# 2 核机：2～4 个线程足够，多了反而抢 GIL
ExecStart=/opt/zhiyu-tuidan/.venv/bin/python -m waitress \
          --listen=127.0.0.1:5180 --threads=4 \
          --connection-limit=200 --channel-timeout=300 \
          wsgi:app
Restart=always
RestartSec=3
# 数据集在内存里，别让内核因为一次批量计算把它换出去
LimitNOFILE=4096
# 让 /healthz 失败时能自动重启（可选）
# ExecStartPost=/bin/sh -c 'sleep 5; curl -fsS http://127.0.0.1:5180/healthz >/dev/null'

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now zhiyu-tuidan
sudo systemctl status zhiyu-tuidan
sudo journalctl -u zhiyu-tuidan -f      # 看日志
```

> `--threads=4` 是实测过的档位：SSE 每个连接占一个线程，4 线程能撑住 4 个同时提问；答辩场景够用。真要提高并发，先看 5.2 的说明，别盲目加线程——瓶颈在 GIL，不在线程数。

### 2.6 nginx 反代（**这一段最容易配错**）

`/etc/nginx/conf.d/zhiyu-tuidan.conf`：

```nginx
server {
    listen 80;
    server_name your-domain.com;

    # 上传上限必须 ≥ ZY_MAX_UPLOAD_MB，否则 30MB 的表会在 nginx 就被 413 拦掉
    client_max_body_size 40m;

    location / {
        proxy_pass http://127.0.0.1:5180;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # ---- SSE 三件套：少任何一条，回答都会「卡几秒然后整段蹦出来」 ----
        proxy_buffering off;              # 不缓冲，块才能逐条到达浏览器
        proxy_cache off;
        proxy_read_timeout 300s;          # 默认 60s，长回答+润色会被掐断
        # --------------------------------------------------------------
    }
}
```

为什么这三条必须写：`/api/chat` 是 SSE。nginx 默认会把上游响应攒在缓冲区里，攒够了再一次性发给浏览器——功能上「没问题」，但「边算边出」的观感全没了，而这是这个项目在答辩上最直观的一个点。

HTTPS 用阿里云控制台的免费证书（下载 nginx 格式，填 `ssl_certificate` / `ssl_certificate_key`），或者 `certbot --nginx`。配好后记得把 `.env` 里的 `ZY_COOKIE_SECURE=1` 打开并重启服务。

### 2.7 安全组

只放行 `80` / `443`。**5180 不要对公网开放**——它没有 HTTPS，且 `X-Forwarded-For` 信任开关是为反代设计的。

---

## 3. 数据放在哪、怎么备份

### 3.1 `data/` 里各是什么

| 文件 | 是什么 | 要不要备份 |
|---|---|---|
| `dataset.db` (+ `-wal` / `-shm`) | **商家导入的数据 + 归因结果**，SQLite | **要**，这是唯一会丢的东西 |
| `staff.db` | 员工账号 | 要（丢了等于所有人重新开号） |
| `memory.db` | **每个账号的长期记忆**（交代过的话、偏好、决定） | 要（丢了不致命，但老板会发现自己说过的话白说了） |
| `dataset_meta.json` | 演示集装载时的元信息快照（`.db` 里也有一份） | 可不备 |
| `industry_cache/` | 行业知识补全的产物（每个行业一份 json，带输入指纹） | 不用（可重建，见 3.4） |
| `reviews_demo.csv` / `_ground_truth.csv` | 服装演示集与标注真值，随代码走 | 不用（在 git 里） |
| `reviews_demo_food.csv` / `_ground_truth_food.csv` | 茶饮演示集与标注真值（切行业时会用到） | 不用（在 git 里） |
| `model.npz` / `model.json` | 训练好的归因模型，随代码走 | 不用（`tools/train_model.py` 可重建） |
| `accounts.json` | 账号初始模板 | 不用 |
| `backup/` | **每次「覆盖导入」前的自动快照**（`core/backup.py`，保留最近 20 份） | 不用单独备，它本身就是备份 |

代码与数据的分界很明确：**`data/` 里以 `.db` 结尾的三个文件是状态**（数据集 / 账号 / 记忆），其余是资产。所以升级代码时 `git pull` 不会碰到数据，备份只需要盯这三个文件（脚本见 3.2，把 `memory.db` 一起 `.backup` 走即可）。

> 顺带回答一个常见疑问：`tests/` 里没有任何数据。评测用的真值在 `data/_ground_truth.csv`（服装）与 `data/_ground_truth_food.csv`（茶饮），演示集是同目录下的两份 `reviews_demo*.csv`。

### 3.2 备份

SQLite 在 WAL 模式下**不能直接 `cp`**（会拷到一个缺了最近事务的半成品）。用官方在线备份命令：

```bash
# /opt/zhiyu-tuidan/backup.sh
#!/bin/bash
set -e
D=/opt/zhiyu-tuidan/data
B=/opt/backup/zyt/$(date +%F)
mkdir -p "$B"
sqlite3 "$D/dataset.db" ".backup '$B/dataset.db'"
sqlite3 "$D/staff.db"   ".backup '$B/staff.db'"
sqlite3 "$D/memory.db"  ".backup '$B/memory.db'"
# 只留 14 天
find /opt/backup/zyt -maxdepth 1 -type d -mtime +14 -exec rm -rf {} +
```

```bash
chmod +x /opt/zhiyu-tuidan/backup.sh
sudo -u zyt crontab -e
# 每天 03:10
10 3 * * * /opt/zhiyu-tuidan/backup.sh >> /var/log/zyt-backup.log 2>&1
```

`.backup` 是原子操作，不需要停服务。

**应用自己也会备份，而且只管两个动作。** 上传接口的「覆盖导入」与「退回演示集」在写库/清库前会把整个 `data/dataset.db` 拷到 `data/backup/dataset-<时间戳>-<旧行数>.db`（`core/backup.py`，走 `sqlite3.Connection.backup`，WAL 下也是一致快照），只保留最近 20 份。它防的不是磁盘坏，而是**误操作**：一个只有表头的 CSV 顶掉整份数据，是上传路径上唯一不可逆的一步。定时脚本防的是机器事故，这两层不重复。

因此 `data/backup/` 不需要进定时备份；真要保留历史，把整个 `data/` 一起 rsync 走更简单。恢复某一份时先停服务，把快照拷回 `data/dataset.db`，再删掉同目录的 `dataset.db-wal` / `-shm`（否则 WAL 里残留的页会和旧库对不上）。

### 3.3 恢复

```bash
sudo systemctl stop zhiyu-tuidan
cp /opt/backup/zyt/2026-03-01/dataset.db /opt/zhiyu-tuidan/data/dataset.db
rm -f /opt/zhiyu-tuidan/data/dataset.db-wal /opt/zhiyu-tuidan/data/dataset.db-shm
sudo systemctl start zhiyu-tuidan
curl -s http://127.0.0.1:5180/healthz | grep -o '"rows":[0-9]*'
```

> 一定要删掉 `-wal` / `-shm`：它们是旧库的未合并事务，留着会把刚恢复的库「回滚」成旧内容。

### 3.4 `data/industry_cache/` 要可写

行业档案层会把这个行业的「知识补全」结果缓存在 `data/industry_cache/<key>.json`，键是**输入指纹**（同一批评价 + 同一个模型版本 → 同一个键）。所以：

- 目录必须存在且运行用户可写。不存在会自动建；建不出来（只读挂载、属主不对）时**不会报错**，只是每次都要重新调一次模型——慢，但功能不受影响。
- **清空它就等于「重新补全一次」**，不需要改任何配置。模型换了版本、或者你觉得补出来的词不对劲，`rm data/industry_cache/*.json` 再点一次「补全行业知识」即可。
- 补全产物只影响**解释口径**（多几个同义词、多几条整改动作），不参与任何数字计算。所以这个目录丢了、旧了、被删了，指标一个都不会变。

```bash
sudo chown -R zyt:zyt /opt/zhiyu-tuidan/data
sudo -u zyt test -w /opt/zhiyu-tuidan/data/industry_cache && echo writable
```

---

## 4. 换成阿里云托管服务：改哪里

这一节是给「以后要上量」留的路。**扩展点已经写在代码里**，但具体的云上实现没有随仓库交付——只给了骨架和注意事项。

### 4.1 换 RDS MySQL（`ZY_STORAGE=mysql`）

扩展点在 `core/store/__init__.py` 的 `register()`：

```python
# core/store/__init__.py 里加一行
from core.store.mysql_store import MySqlStore
BACKENDS["mysql"] = lambda: MySqlStore(
    host=os.environ["ZY_MYSQL_HOST"],
    user=os.environ["ZY_MYSQL_USER"],
    password=os.environ["ZY_MYSQL_PWD"],
    database=os.environ.get("ZY_MYSQL_DB", "zyt"),
)
```

然后 `.env` 写 `ZY_STORAGE=mysql`。**业务代码一行都不用改**——`app.py` / `data_loader` / `rag` / `agent` 只认 `ReviewStore` 那七个方法。

新建 `core/store/mysql_store.py` 时，照 `sqlite_store.py` 抄结构，但有三处必须改，前两处是坑：

1. **列名是中文**。MySQL 默认字符集是 `utf8mb4` 才能存中文列名，建表时显式写 `DEFAULT CHARSET=utf8mb4`，列名一律用反引号包起来（`` `归因证据` ``），否则 `归因` 这种字段名在某些 `sql_mode` 下会被当保留字。
2. **JSON 列别用 `TEXT` 存完再手工 `json.loads`**。MySQL 5.7+ 有原生 `JSON` 类型，读写由驱动负责序列化；如果你沿用 SQLite 那套 `TEXT + json.dumps`，一定要注意 `_restore()` 里的顺序（先文本清洗、再反序列化），这个顺序在 `sqlite_store.py` 里有注释说明为什么不能反。
3. **去重要靠唯一索引，不是靠先查再插**。SQLite 版本是「先 `SELECT k` 拿全量集合，再在内存里判重」（单进程，够用）。多实例并发写时这个做法会漏，必须建 `UNIQUE KEY uq_order (order_id)` 并用 `INSERT IGNORE`，让数据库来判重——`append()` 返回的新增行数取 `cursor.rowcount` 的和。

其余照抄即可：`save` = `DELETE` + 批量 `INSERT`；`append` = 批量 `INSERT IGNORE`；`load` = 分块 `SELECT`（别一次 `fetchall`，20 万行 × 30 列会把内存顶到几百 MB）。

**RDS 侧建议**：引擎 InnoDB、规格 2 核 4G 起、`max_connections ≥ 50`、开自动备份。连接别用「每个请求开一个」——`sqlite_store` 每次开新连接是因为 SQLite 开连接是微秒级；MySQL 不是，要用连接池（`pymysql` + `DBUtils.PooledDB`，或者干脆 `SQLAlchemy`）。

### 4.2 OSS（原文件归档 + 快照）

现在上传的文件是**读完就丢**的，只把归因后的宽表落库。要留原始文件时，在 `app.py` 的 `UploadResource` 里、`data_loader.build_dataset()` **之前**加一次上传：

```python
# app.py UploadResource.post() 里，拿到 raw bytes 之后
if os.environ.get("ZY_OSS_BUCKET"):
    import oss2, datetime
    bucket = oss2.Bucket(oss2.Auth(os.environ["ZY_OSS_AK"], os.environ["ZY_OSS_SK"]),
                         os.environ["ZY_OSS_ENDPOINT"], os.environ["ZY_OSS_BUCKET"])
    key = f"uploads/{datetime.date.today():%Y%m%d}/{filename}"
    bucket.put_object(key, raw)
```

要点：
- **失败不能挡住上传**。OSS 挂了商家还是得能导数据，所以这一段要 `try/except` 包起来，异常写进 `notes`（`app.py` 里已有这个约定：写库失败也是这样处理的）。
- 原始文件是**唯一能证明结论来源**的东西，答辩/审计场景里比什么都重要，值得单独归档。
- 库文件本身也可以每天传到 OSS 做异地副本（`ossutil cp data/dataset.db oss://.../snapshots/`），比自建备份更省事。

### 4.3 百炼（DashScope）

润色层走的是 OpenAI 兼容协议，换上游只需要改三个环境变量，**代码不用动**：

```ini
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus
LLM_API_KEY=<百炼的 API-KEY>
```

`core/llm_client.py` 会用它调 `/chat/completions`。换模型不影响任何校验逻辑——润色层的输出必须逐字对上事实包里的数字，对不上就整段丢弃、退回模板文案（`tests/eval.py` 第 9 节测的就是这个闸门）。也就是说：**换上游最多让文风变，不会让数字变**。

### 4.4 上多台之前必须先解决的三件事

现在的实现是**为单实例写的**，直接在前面挂 SLB 会出问题：

1. **会话不共享**。Flask session 存在客户端 cookie 里（签名是 `SECRET_KEY`），所以只要所有机器 `SECRET_KEY` 相同就没问题——这一条其实已经解决，但登录态里带了角色，改角色时要考虑多机一致性。
2. **SQLite 不能多机共享**。必须换 4.1 的 RDS，否则每台机器看到的是自己那份数据。
3. **数据集装载在进程内存里**。每台机器各自 `load()` 一遍，内存 ×N；而且 `STATE.ensure()` 只在首次访问时装载，**不会感知别处写入**——上传到 A 机器的数据，B 机器要重启才看得见。多实例下要么加一个数据版本号轮询，要么把上传收敛到单点（只有一台机器收上传）。

结论：**先单机跑稳，需要多机时按 4.1 → 4.4.1 → 4.4.3 的顺序改**。

### 4.5 行业档案层：两个接口与一处外部依赖

第十节讲的那层「换行业 = 换解释口径」，在服务端只多出两个接口：

| 接口 | 方法 | 干什么 | 权限 |
|---|---|---|---|
| `/api/dataset/industry` | GET | 读当前行业档案、识别结果、可选清单 | 登录即可 |
| `/api/dataset/industry` | POST | 手动换档（`{"key":"food"}`），并按新档案**重算整表归因** | `dataset` 级 |
| `/api/dataset/industry/enrich` | POST | 调模型补全该行业的原因词与整改动作 | `dataset` 级 |

三点运维上要注意的：

1. **换档不碰数字**。`POST /industry` 走的是「重算归因 + 换文案」，指标仍从原表算；但如果此刻载入的是**内置演示集**，它会连数据一起换（服装表挂茶饮口径会算成一屏「其他」，观感上像坏了）。商家自己上传的表绝不替换。
2. **换档是重活**。7,380 行走一次全表重算约 100–300 ms，3 万行约 1 s 级。它不在问答路径上，但如果你的 nginx `proxy_read_timeout` 配得极短（< 30s），大表换档可能被掐。
3. **`/enrich` 会调外部模型**，一次 5–15 秒（视上游）。它**不在上传路径上**，是界面上那个「补全行业知识」按钮显式触发的，所以不会拖慢正常使用。要彻底关掉这条外部依赖（比如内网演示、不想让数据出网），两个办法：
   - 在 `.env` 里 `LLM_ON=0`（同时关掉润色层与补全，模板文案照常可用）；
   - 或者不配 `LLM_API_KEY`，接口会返回「未配置 LLM_API_KEY，行业知识补全不可用（不影响主流程）」，其余功能一切照旧。

补全的三条纪律（代码里是硬约束，不是约定）：**只加词不换原因体系**（体系外的键整块丢弃）、**不参与任何算数**（补完指标不变）、**失败安静退回**（模型超时/返回垃圾 → 保持原档案，不抛异常）。

---

## 5. 容量与性能（实测）

环境：Windows / Python 3.12 / SSD。ECS 上磁盘 IO 一般更快，但 CPU 单核可能略慢，量级一致。

### 5.1 存储层

| 行数 | 库文件 | 整份写入 `save` | 重传去重 `append` | 读回 `load` | `count` + `periods` |
|---|---|---|---|---|---|
| 7,380（演示集） | 3.5 MB | 0.37 s | 0.16 s | 0.11 s | 26 ms |
| 20,000 | 9.4 MB | 0.93 s | 0.38 s | 0.28 s | 29 ms |
| 50,000 | 23.7 MB | 2.53 s | 0.92 s | 0.79 s | 32 ms |

三条读起来有用的结论：

- **写入是线性的**，没有因为行数增长出现拐点（`executemany` + 单事务）。
- **重传不翻倍**：`append` 那列是「把同一份文件再传一次」的耗时，新增 0 行——去重是先在内存里比对键，不写库。
- **`count` / `periods` 不随行数涨**，因为走的是索引。健康检查不会因为数据多而变慢。

### 5.2 启动与问答

| 行数 | 读库 | 建检索索引 | 装载合计 | 归因问答 | 检索问答 |
|---|---|---|---|---|---|
| 20,000 | 0.29 s | 0.46 s | ~0.8 s | 首问 3.6 s* / 后续 0.1 s | 26 ms |
| 50,000 | 0.70 s | 1.28 s | ~2.0 s | 0.12 s | 64 ms |

\* 首问那 3.6 s 是进程内一次性冷启动（matplotlib 首次导入；若开了稠密路还要加上首次建矩阵），不是数据量导致的。`wsgi.py` 在模块级就把数据装好，装载完成后 `app.py` 会起一个后台线程预热图表渲染，线上不会让用户撞上这一下。

**50,000 行时启动 2 秒、问答 120 毫秒**——这是当前实现能舒服支撑的规模。往上一档（30 万行）启动会到 10 秒级，那时该做的不是优化，而是换 RDS + 只加载需要的周期。

---

## 6. 运维手册

### 6.1 日志

- systemd：`journalctl -u zhiyu-tuidan -f`
- 慢请求：`ZY_SLOW_MS`（默认 800ms）以上的请求会单独打一条带请求编号的日志
- 每个请求有 `rid`，报错时把这个编号记下来，能在日志里定位到唯一一条

### 6.2 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| 启动报 `unable to open database file` | `data/` 属主不是运行用户 | `chown -R zyt:zyt /opt/zhiyu-tuidan/data` |
| 上传 413 | nginx `client_max_body_size` 小于上传体 | 改成 ≥ `ZY_MAX_UPLOAD_MB` + 8m |
| 回答「卡几秒然后整段蹦出来」 | nginx 缓冲了 SSE | 2.6 的三条 `proxy_buffering off` 等 |
| 回答中途断开 | `proxy_read_timeout` 太短 | 改 300s |
| 所有人都被要求重新登录 | `SECRET_KEY` 每次启动都变（文件不可写 + 没配环境变量） | 显式配 `SECRET_KEY` |
| 数据「回到演示集」 | 库文件被删/权限错，`load()` 返回 `None` 后退回演示集 | 看 `/healthz` 的 `storage.ready` 与 `source` |
| `dataset.db-wal` 一直变大 | 有长事务或读连接没关 | 重启服务会 checkpoint；持续增长要查是不是 NFS 挂载盘 |
| 内存缓慢上涨 | 大表 + 多线程各自持有切片 | 看 5.2 的规模上限，超过就换 RDS 分页 |
| 点「补全行业知识」报「未配置 LLM_API_KEY」 | 补全与润色共用一个 key | 配 `LLM_API_KEY`，或忽略——补全只是锦上添花 |
| 补全每次都跑十几秒、缓存命中不了 | `data/industry_cache/` 不可写，缓存存不下来 | `chown -R zyt:zyt data/`；日志里没有 `cache=hit` 就是这个问题 |
| 换行业后归因全落到「其他」 | 挂着 A 行业的表却套了 B 行业的原因体系 | 上传自己的表时让系统自识别，别手动换档；演示集则会自动换数据 |

### 6.3 升级代码

```bash
cd /opt/zhiyu-tuidan
sudo -u zyt git pull
sudo -u zyt .venv/bin/python -m pip install -r requirements.txt   # 依赖可能变
sudo systemctl restart zhiyu-tuidan
curl -s http://127.0.0.1:5180/healthz
```

数据在 `data/`，不在 git 里，`git pull` 不会碰它。归因模型换了版本也不用管：`dataset_meta` 里存了模型指纹（`model_sig`），装载时发现库里是旧模型的归因结果会自动重算一次并回写。

---

## 7. 上线检查清单

- [ ] `.env` 里 `SECRET_KEY` 已显式指定且 ≥ 32 位
- [ ] `ZY_ENV=prod`、`ZY_COOKIE_SECURE=1`、`ZY_TRUST_PROXY=1`
- [ ] nginx 已配 `proxy_buffering off` + `proxy_read_timeout 300s` + `client_max_body_size`
- [ ] 安全组只开 80/443，5180 不对公网
- [ ] `data/` 属主正确，且 `.db` 在备份任务里
- [ ] `curl /healthz` 返回 `rows > 0` 且 `storage.ready = true`
- [ ] 用 `laoban` 登录、上传一份真实表格、问一个跨意图问题（验证多模块拆解）、重启一次确认数据还在
- [ ] 换一次行业档案，确认 KPI 名字变了、数字没变（这是「换解释不换数字」的验收动作）
- [ ] `data/industry_cache/` 可写（否则补全永远命中不了缓存）
- [ ] 演示账号密码已改（`data/staff.db` 里默认是 `123456`）
