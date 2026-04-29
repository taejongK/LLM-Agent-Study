# LLM Agent Study

LLM 에이전트의 핵심 개념과 구현 패턴을 직접 실습하며 정리하는 저장소.

## Why?

LLM이 단순 텍스트 생성을 넘어 **도구를 사용하고, 계획을 세우고, 자율적으로 행동하는 에이전트**로 진화하고 있다.
이 저장소는 그 과정에서 필요한 핵심 빌딩 블록들을 하나씩 깊이 파보면서 정리한 학습 기록이다.

## Topics

| # | 주제 | 설명 | 상태 |
|---|------|------|------|
| 1 | [Tool Calling](./tool_calling/) | LLM이 외부 함수를 호출하는 패턴 (Function Calling) | :white_check_mark: |
| 2 | Structured Output | JSON 등 정형화된 출력 생성 및 제어 | :hourglass: |
| 3 | RAG | 검색 증강 생성 — 외부 지식 주입 | :hourglass: |
| 4 | Planning & Reasoning | CoT, ReAct, Reflection 등 추론 전략 | :hourglass: |
| 5 | Memory | 단기/장기 메모리 설계와 구현 | :hourglass: |
| 6 | Multi-Agent | 여러 에이전트 협업 패턴 | :hourglass: |
| 7 | Evaluation | 에이전트 성능 평가 방법론 | :hourglass: |

> 새로운 주제는 디렉토리를 추가하고 이 표를 업데이트하면 됩니다.

## Structure

```
agent_study/
├── README.md              # 이 파일
├── tool_calling/          # Topic 1: Tool Calling
│   ├── README.md          # 개념 정리 & 실습 노트
│   ├── test_tool_calling.py
│   └── models/
├── <topic_name>/          # 새 주제 추가 시
│   ├── README.md
│   └── ...
└── ...
```

## 각 토픽 디렉토리 구조 컨벤션

```
<topic_name>/
├── README.md              # 개념 정리, 핵심 인사이트, 실습 기록
├── *.py                   # 실습 코드
└── models/ or data/       # 필요시 모델/데이터
```

## Environment

- Apple Silicon Mac
- Python 3.x
- llama.cpp (로컬 모델 서빙)
- Anthropic Claude API / OpenAI 호환 API
