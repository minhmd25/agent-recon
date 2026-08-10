# Recon Agent

Tool tự động khám phá bề mặt web/API bằng Playwright. Tool thu thập endpoint từ traffic runtime, JavaScript bundle, tài liệu API, form, route phía client, iframe, popup, worker và một số nguồn thụ động khác; sau đó xuất báo cáo JSON và Markdown.

> Chỉ chạy trên hệ thống bạn sở hữu hoặc đã được cấp phép kiểm thử. Chế độ mặc định ưu tiên độ phủ; với lần chạy đầu tiên nên bật `--safe-mode`, giới hạn tốc độ và phạm vi host.

## Yêu cầu

- Python 3.10 trở lên
- Chromium do Playwright quản lý
- Linux, macOS hoặc Windows/WSL

## Cài đặt

```bash
git clone <repository-url>
cd agent-recon

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
python -m playwright install chromium
```

Nếu chỉ cần chạy tool, không phát triển hoặc chạy test:

```bash
pip install -e .
python -m playwright install chromium
```

Sau khi cài, có thể dùng một trong hai lệnh tương đương:

```bash
recon-agent --help
python -m recon_agent --help
```

## Chạy nhanh

Lần chạy đầu tiên nên dùng cấu hình an toàn, không gọi LLM:

```bash
recon-agent \
  --url https://app.example.test \
  --safe-mode \
  --no-llm \
  --respect-robots \
  --rate-limit 2 \
  --max-pages 50
```

Mặc định kết quả được ghi vào `./recon_output/<timestamp>/`.

## Chạy bằng file cấu hình

Tạo file cấu hình local từ mẫu có sẵn. `config.local.yaml` đã được gitignore để tránh commit nhầm credential:

```bash
cp config.example.yaml config.local.yaml
recon-agent --config config.local.yaml
```

Ví dụ cấu hình tối thiểu:

```yaml
target_url: "https://app.example.test/"
headless: true
output_dir: "./recon_output"

scope:
  enabled: true
  hosts:
    - "app.example.test"
    - "api.example.test"
  respect_robots: true

safety:
  safe_mode: true
  click_unclassified_controls: false
  rate_limit_rps: 2
  submit_mutating_forms: false
  require_auth: false

policy:
  interaction_allow_patterns: []
  interaction_deny_patterns: []
  interaction_always_deny_patterns: []
  passive_probe_paths:
    - "/sitemap.xml"
  ignored_crawl_query_params: []
  navigation_query_params: []
  challenge_url_patterns: []
  challenge_status_codes: []

budget:
  max_pages: 50
  max_interactions_per_page: 50
  max_consecutive_interaction_failures: 5
  max_consecutive_no_discovery_interactions: 5
  max_interaction_seconds_per_page: 20
  max_pages_per_url_template: 5
  max_crawl_seconds: 600
  max_js_scan_seconds: 30
  max_js_fetch_seconds: 5

auth:
  enabled: false

llm:
  enabled: false
```

Nếu ứng dụng gọi API trên host khác, cần thêm host đó vào `scope.hosts`; nếu không, các request ngoài scope sẽ không được chủ động khám phá. Không nên dùng `--no-scope` trừ khi bạn hiểu rõ phạm vi được phép kiểm thử.

`budget.max_interactions_per_page` là trần cứng cho số control trên mỗi URL/state. Crawler còn dừng sớm khi click liên tiếp không tạo thêm API/route/form, khi hết ngân sách thời gian của trang hoặc khi một URL family đã đủ mẫu và đạt đồng thuận UI-state. Hàng đợi ưu tiên family có ít state đã quan sát, nên một họ URL lớn không chiếm hết thời gian. `max_crawl_seconds` giới hạn crawl; `max_js_scan_seconds` và `max_js_fetch_seconds` ngăn bước quét bundle trước/sau crawl kéo dài vô hạn khi CDN không phản hồi. Crawler tự ưu tiên đóng modal, không click control phía sau overlay và đọc lại DOM sau mỗi interaction.

Core crawler không chứa danh sách tên route hoặc từ khóa theo sản phẩm/ngôn ngữ. Những ngoại lệ thực sự thuộc target được khai báo trong `policy`: regex cho phép/từ chối interaction, đường dẫn tài liệu cần probe, query param bỏ qua khi định danh crawl, query param đánh dấu payload navigation, và tín hiệu challenge. Với JavaScript bundle, tool tin request-call syntax trước rồi học namespace endpoint từ traffic/runtime evidence; nó không mặc định coi `api`, `rest` hay một segment cụ thể là API.

Khi có response thực, tool còn dùng MIME type để tách HTML/component navigation payload khỏi API; vì vậy các framework route không cần một danh sách query param cố định. `policy.navigation_query_params` chỉ còn là override cho transport không cung cấp content type đủ rõ.

Các cờ CLI sẽ ghi đè giá trị tương ứng trong file cấu hình.

## Đăng nhập

Cách an toàn hơn là lưu tài khoản test trong `config.local.yaml`:

```yaml
auth:
  enabled: true
  login_url: "https://app.example.test/login"
  username: "test-user@example.test"
  password: "replace-me"
```

Sau đó chạy:

```bash
recon-agent --config config.local.yaml
```

Cũng có thể truyền `--username`, `--password` và `--login-url`, nhưng password trên command line có thể xuất hiện trong shell history hoặc danh sách process. Chỉ dùng tài khoản test có quyền hạn tối thiểu.

## Dùng LLM để làm giàu kết quả

LLM là tùy chọn. Chế độ `--no-llm` vẫn thực hiện discovery theo luật và cho kết quả ổn định, phù hợp CI hoặc môi trường offline.

Với Anthropic API:

```bash
export ANTHROPIC_API_KEY="your-api-key"
recon-agent --url https://app.example.test --safe-mode
```

Với gateway tương thích Anthropic:

```bash
export ANTHROPIC_BASE_URL="https://llm-gateway.example.test"
export ANTHROPIC_AUTH_TOKEN="your-token"

recon-agent \
  --url https://app.example.test \
  --llm-base-url "$ANTHROPIC_BASE_URL" \
  --llm-auth bearer \
  --safe-mode
```

Với OpenAI-compatible Chat Completions gateway, nên để secret trong file local đã gitignore thay vì YAML:

```bash
printf '%s\n' 'RECON_LLM_API_KEY=replace-me' > .env.recon
chmod 600 .env.recon
```

```yaml
llm:
  enabled: true
  provider: "openai-compatible"
  model: "gateway/model-id"
  base_url: "http://localhost:20128/v1"
  auth_style: "bearer"
  api_key_env: "RECON_LLM_API_KEY"
  api_key_file: ".env.recon"
  max_tokens_per_call: 4096
  request_timeout_seconds: 60
  max_retries: 2
  max_form_repair_attempts: 2
  max_js_enrichment_calls: 5
  max_js_enrichment_seconds: 30
```

Có thể đổi model bằng `--llm-model <model-name>` hoặc trong phần `llm` của YAML.

LLM chỉ được gọi cho form có constraint/semantics khó, biểu thức request JavaScript chưa giải được nhưng có bằng chứng call-site, và enrichment endpoint cuối phiên. Enrichment có schema gồm category, summary, sensitivity, auth likelihood, confidence và evidence basis; đây là suy luận riêng, không được trộn với status/content-type/source đã quan sát. Các endpoint document, navigation payload và static asset không bị gửi đi enrich.

## Các tùy chọn thường dùng

| Tùy chọn | Ý nghĩa |
| --- | --- |
| `--url URL` | URL mục tiêu; ghi đè `target_url` trong config |
| `--config PATH` | Đường dẫn file YAML |
| `--output PATH` | Thư mục chứa kết quả |
| `--safe-mode` | Bật guardrail và tránh hành động có khả năng thay đổi dữ liệu |
| `--no-llm` | Tắt hoàn toàn bước làm giàu bằng LLM |
| `--respect-robots` | Tuân thủ `robots.txt` |
| `--rate-limit N` | Giảm nhịp tương tác/crawl trên từng host |
| `--max-pages N` | Giới hạn số trang được crawl |
| `--headful` | Hiện cửa sổ trình duyệt để quan sát/debug |
| `--stop-after-phase 0..3` | Dừng sau một phase để debug |
| `--no-auth` | Tắt đăng nhập dù config đang bật |
| `-v` / `-q` | Tăng hoặc giảm mức log |

Ví dụ debug trình duyệt:

```bash
recon-agent --config config.local.yaml --headful -v
```

Chỉ chạy discovery thụ động và dừng sớm:

```bash
recon-agent --url https://app.example.test --no-llm --stop-after-phase 1
```

## Kết quả đầu ra

Mỗi lần chạy tạo một thư mục riêng, thường gồm:

- `report.json`: dữ liệu có cấu trúc để xử lý tiếp bằng script hoặc CI.
- `report.md`: báo cáo dễ đọc, tổng hợp endpoint và bằng chứng phát hiện.

`report.json` còn chứa `state_graph`: các URL/state đã phát hiện, cạnh seed/live/interaction, chữ ký state và thống kê số node đã thăm. Graph dùng URL identity chính xác; URL-family chỉ dùng để xếp ưu tiên và chỉ được prune sau khi fingerprint DOM đạt đồng thuận.

Log tiến trình được ghi ra terminal; khi kết thúc, tool in chính xác đường dẫn của hai báo cáo.

Discovery hiện bao phủ các nguồn đáng chú ý sau:

- XHR/fetch, WebSocket, SSE và beacon quan sát được khi chạy trang.
- Request từ iframe, popup và worker.
- JavaScript bundle và dynamic chunk.
- OpenAPI/Swagger, sitemap, metadata OIDC và tài liệu tại các path đã cấu hình.
- Form, route phía client, modal, nội dung xuất hiện khi scroll.
- GraphQL endpoint và operation name quan sát được.

Không công cụ black-box nào đảm bảo tìm được mọi endpoint. Endpoint chỉ tồn tại ở backend, feature flag chưa bật, luồng cần quyền khác, deep link không được tham chiếu hoặc hành vi chưa được kích hoạt có thể không xuất hiện trong báo cáo.

## Kiểm tra và phát triển

```bash
pip install -e '.[dev]'
python -m playwright install chromium

pytest -q
ruff check .
```

## Lỗi thường gặp

- **Playwright báo thiếu browser executable:** chạy `python -m playwright install chromium`.
- **LLM tự tắt vì thiếu credential:** đặt biến trong `api_key_env`, cấu hình `api_key_file`, hoặc chạy rõ ràng với `--no-llm`.
- **Không thấy API ở subdomain khác:** thêm API host vào `scope.hosts`.
- **Login không thành công:** chạy với `--headful -v`, kiểm tra lại `login_url` và dùng tài khoản test không có MFA nếu luồng tự động chưa hỗ trợ MFA.
- **Kết quả quá lớn hoặc crawl lâu:** giảm `max_pages`, `max_pages_per_url_template` hoặc `max_crawl_seconds`; thử `--stop-after-phase` để xác định phase gây tốn thời gian. Tăng `rate_limit_rps` làm nhanh hơn nhưng chỉ nên làm khi bạn có quyền và target chịu được tải.
