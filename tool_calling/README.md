# Tool Calling

LLM이 외부 함수를 호출할 수 있게 하는 패턴. 텍스트 대신 structured JSON을 출력해서 시스템이 실제 함수를 실행한다.

## 실행 방법

### 1. 모델 다운로드

```bash
pip install huggingface_hub

huggingface-cli download bartowski/google_gemma-4-E2B-it-GGUF \
  --include "google_gemma-4-E2B-it-Q4_K_M.gguf" \
  --local-dir ./models/
```

### 2. llama-server 실행

```bash
# brew로 설치
brew install llama.cpp

# 서버 실행
llama-server \
  --model ./models/gemma-4-E2B-it-Q4_K_M.gguf \
  --chat-template gemma \
  --port 8080 \
  --ctx-size 8192
```

서버가 뜨면 `http://localhost:8080/v1` 에서 OpenAI 호환 API를 사용할 수 있다.

### 3. 테스트 실행

```bash
pip install openai httpx

python test_tool_calling.py
```

실행하면 "에이전트 관련 최신 논문을 찾아줘"라는 질문으로 arXiv 논문 검색 Tool Calling을 테스트한다.

---

## 개념 정리

### Tool Calling이란?

- 보통 LLM은 text-to-text인데, "오늘 날씨 알려줘", "내 예약 확인해줘" 같은 요청은 LLM 혼자 처리할 수 없다
- Tool Calling은 LLM이 "이 함수를 호출해줘"라고 시스템에 **구조화된 신호(JSON)** 를 보내는 패턴
- 실제 함수 실행은 LLM이 아닌 **서버 측**에서 수행한다

### 실행 흐름

```
User: "에이전트 관련 최신 논문을 찾아줘"
        │
        ▼
  [서버] messages + tools 정의를 LLM에 전송
        │
        ▼
  [LLM] "search_arxiv를 호출해야겠다" → tool_use 블록 반환 (텍스트가 아닌 JSON)
        │
        ▼
  [서버] tool_use 파싱 → 실제 arXiv API 호출 → 결과를 tool_result로 다시 LLM에 전송
        │
        ▼
  [LLM] 검색 결과를 받아서 자연어 응답 생성
        │
        ▼
  User: "최근 에이전트 관련 논문 3편을 찾았습니다..."
```

### 핵심 구성 요소

#### 1. Tool 정의 (JSON Schema)

LLM에게 "이런 함수를 쓸 수 있어"라고 알려주는 스펙이다.

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_arxiv",
        "description": "Search for academic papers on arXiv.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "검색 키워드"},
                "max_results": {"type": "integer", "default": 3}
            },
            "required": ["query"]
        }
    }
}]
```

#### 2. Dispatch 함수

LLM이 반환한 tool call을 받아서 실제 함수로 라우팅한다.

```python
async def dispatch_tool(name: str, arguments: dict) -> str:
    match name:
        case "search_arxiv":
            return await search_arxiv(**arguments)
        case _:
            return f"Unknown tool: {name}"
```

#### 3. 메인 루프 (핵심 로직)

```
1) user message → LLM에 전송 (tools 정의 포함)
2) LLM 응답에 tool_calls가 있으면 → dispatch로 실제 실행
3) 실행 결과를 tool_result로 다시 LLM에 전송
4) LLM이 최종 자연어 응답 생성
```

- `tool_choice="auto"` — LLM이 tool 호출 여부를 스스로 판단
- tool call이 없으면 일반 텍스트 응답으로 처리

### 로컬 모델 서빙: llama-cpp-python vs llama-server

|              | **llama-cpp-python**          | **llama-server**              |
|--------------|-------------------------------|-------------------------------|
| 방식         | Python 바인딩으로 직접 로드      | llama.cpp 서버 + HTTP 통신      |
| Tool calling | gemma4에서 아직 불안정           | 안정적 (OpenAI 호환 API)         |
| 설치         | 컴파일 필요, 까다로움             | 바이너리 하나로 실행               |
| 권장         | X                              | **O**                          |

**llama-server를 선택한 이유**: OpenAI 호환 API를 그대로 노출하므로 `base_url`만 바꾸면 기존 코드를 그대로 쓸 수 있다.

### 서빙 파라미터 레퍼런스

<details>
<summary>llama-server 전체 파라미터 (클릭해서 펼치기)</summary>

```bash
llama-server \
  # ── 모델 ──
  --model ./models/gemma-4-E2B-it-Q4_K_M.gguf \
  --alias gemma4-e2b \

  # ── 컨텍스트 & 메모리 ──
  --ctx-size 8192 \           # KV cache 크기 (토큰)
  --batch-size 512 \          # prompt processing 배치
  --ubatch-size 512 \         # micro-batch
  --cache-type-k q8_0 \       # KV cache K 양자화 (f16/q8_0/q4_0)
  --cache-type-v q8_0 \       # KV cache V 양자화

  # ── GPU ──
  --n-gpu-layers 99 \         # 99 = 전체 레이어 GPU 오프로딩
  --split-mode row \          # 멀티 GPU 분할 방식

  # ── CPU 스레드 ──
  --threads 4 \               # 생성 스레드 (M시리즈 P코어 수)
  --threads-batch 4 \         # prompt processing 스레드
  --threads-http 4 \          # HTTP 처리 스레드

  # ── 동시성 ──
  --parallel 1 \              # 동시 요청 슬롯 수
  --cont-batching \           # continuous batching
  --slot-prompt-similarity 0.5 \

  # ── 생성 기본값 ──
  --temp 0.8 \
  --top-k 40 \
  --top-p 0.95 \
  --min-p 0.05 \
  --repeat-penalty 1.1 \
  --repeat-last-n 64 \
  --seed -1 \                 # -1 = 매번 랜덤

  # ── 채팅 템플릿 ──
  --jinja \                   # GGUF 내장 jinja template (tool calling 필수)

  # ── 서버 ──
  --host 127.0.0.1 \
  --port 8080 \
  --timeout 600 \
  --no-webui                  # Web UI 비활성화 (API 전용)
```

</details>
