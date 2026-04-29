import json
import asyncio
import httpx
from openai import OpenAI

# llama.cpp 기반의 OpenAI 호환 API 서버에 연결하는 클라이언트 설정
client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed"
)

MODEL = "gemma-4-E2B-it-Q4_K_M.gguf"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": (
                "Search for academic papers on arXiv. "
                "Use when asked about research papers or academic topics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query":{
                        "type": "string",
                        "description": "Search keywords (e.g. 'LLM tool calling 2026')",
                    },
                    "max_results":{
                        "type": "integer",
                        "description":"Number of papers to return",
                        "default":3,
                    }
                },
                "required": ["query"]
            }
        }
    }
]

# arxiv 검색
async def search_arxiv(query: str, max_results: int = 3) -> str:
    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    async with httpx.AsyncClient() as http:
        response = await http.get(url, params=params, timeout=10.0)
        response.raise_for_status() # 이건 뭐지? -> HTTP 오류가 발생하면 예외를 발생시킴
        
    import xml.etree.ElementTree as ET # 이건 뭐지? -> XML 데이터를 파싱하기 위한 라이브러리
    root = ET.fromstring(response.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"} # XML 네임스페이스 정의
    
    papers = []
    for entry in root.findall("atom:entry", ns):
        title   = entry.find("atom:title", ns).text.strip()
        summary = entry.find("atom:summary", ns).text.strip()
        link    = entry.find("atom:id", ns).text.strip()
        authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)[:3]]
        papers.append(
            f"Title: {title}\n"
            f"Authors: {', '.join(authors)}\n"
            f"Link: {link}\n"
            f"Abstract: {summary}...\n"
        )
    return "\n---\n".join(papers) if papers else "No papers found."

async def dispatch_tool(name: str, arguments: dict) -> str:
    match name:
        case "search_arxiv":
            return await search_arxiv(**arguments)
        case _:
            return f"Unknown tool: {name}"
        
        
# 메인 루프
async def chat_with_tools(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]
    print(f"\n[USER] {user_message}")
    
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )
    
    assistant_msg = response.choices[0].message
    
    if not assistant_msg.tool_calls:
        # Tool calling 미지원이거나 필요 없다고 판단한 경우
        print(f"[ASSISTANT - no tool call] {assistant_msg.content}")
        return assistant_msg.content
    
    print(f"[TOOL CALL DETECTED] {assistant_msg.tool_calls[0].function.name}")
    messages.append(assistant_msg) # Assistant 메시지 추가
    
    for tool_call in assistant_msg.tool_calls:
        fn_name = tool_call.function.name
        fn_args = json.loads(tool_call.function.arguments)
        print(f". -> args: {fn_args}")
        
        result = await dispatch_tool(fn_name, fn_args)
        
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result
        })
        
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )
    
    final_text = final_response.choices[0].message.content
    print(f"[FINAL ASSISTANT RESPONSE]\n{final_text}")
    return final_text

if __name__ == "__main__":
    asyncio.run(chat_with_tools("에이전트 관련 최신 논문을 찾아줘"))