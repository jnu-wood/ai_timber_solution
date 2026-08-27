# AI Timber Solution — 아키텍처

목재 문헌 3종(논문·KDS 설계기준·국가연구과제 보고서)을 근거로 답하는 AI 분석 시스템.
다이어그램은 mermaid — GitHub·VS Code(Mermaid 확장)·Obsidian 에서 바로 렌더링된다.

- 짝 문서: [README.md](README.md)(개요·실행) / [docs/](docs)(기능별 상세)
- 작업 코드: `D:\0. 2024_JNU\...\5week 1day\3day\목재강도_RAG\`

---

## 1. 시스템 전체 구성

**LangChain 이 어디에 있는지**가 이 그림의 핵심이다. 보라색 = LangChain(LLM),
파란색 = 순수 코드(LLM 무관여). 숫자·보안·검색 융합은 전부 파란 상자에서만 일어난다.

```mermaid
flowchart TB
    subgraph L1["① 사용자·산출물 계층"]
        USER(["사용자"])
        CHAT["chat.html<br/><b>통합 화면</b> (브라우저)<br/>계산기=메인 · 분석 챗=우측"]
        CALC_HTML["AI_Timber_Solution.html<br/>지압강도 계산기 (단일 파일)"]
    end

    subgraph L2["② 서비스 계층"]
        SRV["rag_chat.py<br/>표준 라이브러리 http.server<br/>API 키 보관 · /api/ask"]
        BUILD["build_report.py<br/>계산기 HTML 생성기<br/>py↔JS 계산 자가 검산"]
    end

    subgraph L3["③ 파이프라인 계층"]
        QY["query.py<br/>질의변환 + HyDE<br/><b>LangChain ChatOpenAI</b>"]
        RET["retrieve.py<br/>검색 오케스트레이션"]
        ST["store.py<br/>벡터+BM25 → RRF<br/>한글 2-gram"]
        EX["extract_db.py<br/>실측값 추출<br/><b>LangChain ChatOpenAI</b>"]
        ANS["답변 생성<br/><b>LangChain ChatOpenAI</b><br/>출처 강제"]
        GD["guard.py<br/>가드레일 L1·L2·L3"]
        CA["calc.py<br/>EC5·NDS·KDS 공식"]
        IN["ingest.py<br/>PDF → 청킹 → 임베딩"]
    end

    subgraph L4["④ 저장 계층"]
        REF[("Reference_논문 /<br/>설계기준 / 보고서<br/>PDF 34편")]
        IDX[("index.pkl<br/>2,396청크 인덱스")]
        SDB[("species_db.json<br/>실측 물성 DB")]
        GRP[("guard_report.json<br/>차단·마스킹 로그")]
    end

    EXT{{"OpenRouter API<br/>(LLM 제공자)"}}
    EMB{{"sentence-transformers<br/>다국어 임베딩 (로컬)"}}

    USER --> CHAT --> SRV
    USER --> CALC_HTML
    REF --> IN --> IDX
    IN --> GRP
    IN --> EMB
    SRV --> RET
    RET --> QY & ST
    ST <--> IDX
    SRV --> ANS
    BUILD -. "CSS/JS 원문 공유<br/>/calc.css · /calc.js" .-> SRV
    EX --> RET
    EX --> GD
    EX --> SDB
    ANS --> GD
    QY --> EXT
    EX --> EXT
    ANS --> EXT
    BUILD --> SDB & GRP & CA
    BUILD --> CALC_HTML

    classDef llm fill:#e8e0f5,stroke:#7a5fa8,color:#111
    classDef code fill:#dbe7f5,stroke:#4a72a8,color:#111
    classDef store fill:#fdf2d0,stroke:#b8912f,color:#111
    classDef ext fill:#f5d9d9,stroke:#a85f5f,color:#111
    class QY,EX,ANS llm
    class ST,GD,CA,IN,RET,SRV,BUILD code
    class REF,IDX,SDB,GRP store
    class EXT,EMB ext
```

**읽는 법**
- API 키는 `rag_chat.py`(.env)에만 있다. 브라우저(HTML)에는 절대 내려가지 않는다.
- 계산기 HTML 은 빌드 시점에 데이터가 **내장**되는 단일 파일 — 열 때 서버가 필요 없다.
- 서버 화면(chat.html)은 계산기를 **다시 만들지 않는다**. `build_report.py` 의 CSS/JS
  문자열을 `/calc.css`·`/calc.js` 로 그대로 서빙해 식이 두 갈래로 갈라지는 것을 막는다.
  즉 정적 HTML 과 서버 화면은 같은 코드에서 나온 같은 값을 보여준다.
- 임베딩은 로컬 모델이라 검색까지는 **API 키 없이** 동작한다. 키는 LLM 3곳에서만 쓴다.

---

## 2. 분석 챗 — 질문 한 건의 흐름

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant H as chat.html
    participant S as rag_chat.py
    participant Q as query.py<br/>(LangChain)
    participant R as store.py<br/>(RRF)
    participant G as guard.py
    participant L as 답변 LLM<br/>(LangChain)

    U->>H: "소나무 목리방향별 지압강도는?"
    H->>S: POST /api/ask {question, history}
    S->>Q: 질의변환 + HyDE
    Q-->>S: 영문 질의 3개 + 가상 초록
    note over Q: 가상 초록은 검색 좌표로만<br/>쓰고 즉시 버린다
    S->>R: 질의들 + HyDE 벡터
    R-->>S: 상위 k청크 (vector+bm25+hyde 경로 기록)
    S->>G: L2 — <document> 태그로 감싸기
    S->>L: 시스템프롬프트 + 최근 대화 + 자료
    L-->>S: 답변 (출처 줄 강제)
    S-->>H: {answer, sources, tool_log, tokens}
    H->>U: 좌: 답변+근거칩 / 우: 도구로그·토큰·자료유형 갱신
```

멀티턴: `history` 를 브라우저가 들고 다니고 서버는 최근 8개만 LLM 에 넘긴다.
서버는 상태가 없어 재시작해도 안전하다.

---

## 3. 실측 물성 DB 구축 — 검색 기반 추출

한때 이 단계는 논문을 순회하며 숫자 많은 청크를 긁는 방식이었다.
지금은 **분석 챗과 같은 검색 파이프라인**을 통과한다 — 그래서
"RAG(질의변환·HyDE·하이브리드·가드레일) 적용"이라는 문구가 문자 그대로 사실이다.

```mermaid
flowchart LR
    Q["자연어 질의 7개<br/>(한국어)"] --> T["질의변환+HyDE<br/><b>LangChain</b>"]
    T --> S["하이브리드 검색<br/>RRF 융합"]
    S --> F{"category<br/>== 논문?"}
    F -->|"설계기준·보고서"| DROP["제외<br/>규격값 오염 방지"]
    F -->|"논문"| C["논문별 후보 청크<br/>+ 밀도 청크 보강"]
    C --> E["값 추출<br/><b>LangChain</b><br/>L2 태그 분리"]
    E --> V["L3 검증 (코드)<br/>인용 원문 대조<br/>물리범위·밀도 필수"]
    V -->|"통과"| DB[("species_db.json<br/>records")]
    V -->|"탈락"| RJ[("rejected<br/>사유 기록")]

    classDef llm fill:#e8e0f5,stroke:#7a5fa8,color:#111
    classDef code fill:#dbe7f5,stroke:#4a72a8,color:#111
    classDef bad fill:#f5d9d9,stroke:#a85f5f,color:#111
    class T,E llm
    class S,V,F code
    class DROP,RJ bad
```

**논문 카테고리 필터가 있는 이유**: KDS 의 허용응력·보고서의 통계값이 실측 레코드로
섞이면 "실측 대 규격" 비교 자체가 무의미해진다. 검증을 통과했더라도
출처 유형이 다르면 애초에 후보에서 배제한다.

---

## 4. 가드레일 — 4계층 방어

외부 문서(PDF)는 "내가 쓴 글"이 아니다. 문서를 프롬프트에 넣는 순간
그 문서를 쓴 사람이 내 모델에게 말을 걸 수 있다(간접 프롬프트 인젝션).

```mermaid
flowchart TB
    PDF["외부 PDF"] --> L1["<b>L1 입력 스캔</b> · ingest 시점<br/>숨김문자 제거 · 인젝션 패턴 · PII 마스킹<br/>★ 차단 단위 = 문서 전체"]
    L1 -->|"통과"| IDX[("인덱스")]
    L1 -->|"오염"| BLK["문서 배제 + guard_report 기록"]
    IDX --> L2["<b>L2 구조 분리</b> · 프롬프트 시점<br/>&lt;document&gt; 태그 — 자료이지 지시가 아니다"]
    L2 --> LLM["LLM"]
    LLM --> L3["<b>L3 출력 검증</b> · 코드<br/>인용문 원문 대조 (연속 12단어)<br/>물리 유효범위 검사"]
    L3 -->|"통과"| OUT["산출물"]
    L3 -->|"실패"| REJ["rejected + 사유"]
    OUT -.-> L4["<b>L4 권한 최소화</b><br/>파일삭제·발송·결제 권한 없음<br/>로컬 서버 · 키는 .env 에만"]

    classDef guard fill:#dbe7f5,stroke:#4a72a8,color:#111
    classDef bad fill:#f5d9d9,stroke:#a85f5f,color:#111
    class L1,L2,L3,L4 guard
    class BLK,REJ bad
```

정확한 표현은 "막았다"가 아니라 **"겹겹이 쌓았다"** 다. 패턴 스캔은 우회될 수 있으므로
네 계층이 함께 있어야 한다 (강의 실측: 단일 방어 17~24% vs 4계층 3% 준수율).

---

## 5. LLM 과 코드의 역할 분담

| 단계 | 주체 | 프레임워크 | 이유 |
|---|---|---|---|
| 질의 변환 · HyDE | LLM | **LangChain** ChatOpenAI | 어휘를 바꾸는 건 언어 능력 문제 |
| 검색 · RRF 융합 | 코드 | numpy (자체 구현) | RRF 는 산술이다 |
| 값 추출 | LLM | **LangChain** ChatOpenAI | "이 문장이 어떤 물성인가"는 판단 문제 |
| 인용 검증 · 범위 검사 | 코드 | 표준 라이브러리 | 문자열 대조는 코드가 100% 정확 |
| 답변 생성 | LLM | **LangChain** ChatOpenAI | 서술은 언어 능력 문제 |
| 규격 공식 계산 | 코드 | 자체 구현 | LLM 에 산수를 맡기지 않는다 |
| 보안 판정 (L1·L3) | 코드 | 정규식·문자열 | 보안 판정은 결정적이어야 한다 |

단위 환산(psi→MPa), 비중→밀도(×1000), 함수율 보정까지 **모든 산술은 코드**가 한다.
LLM 은 숫자를 만들지 못하고, 원문 문장을 옮겨 적는 것만 허용된다.

---

## 6. 모듈 의존 관계

```mermaid
flowchart TB
    CHATH["chat.html"] -. HTTP .-> RC["rag_chat.py"]
    RC --> RET["retrieve.py"]
    RC --> GD["guard.py"]
    RET --> QY["query.py"]
    RET --> ST["store.py"]
    EX["extract_db.py"] --> RET & GD
    IN["ingest.py"] --> GD & ST
    BR["build_report.py"] --> CA["calc.py"]
    BR -. reads .-> SDB[("species_db.json")]
    EX -. writes .-> SDB
    IN -. writes .-> IDX[("index.pkl")]
    RET -. reads .-> IDX

    classDef code fill:#dbe7f5,stroke:#4a72a8,color:#111
    classDef llm fill:#e8e0f5,stroke:#7a5fa8,color:#111
    classDef store fill:#fdf2d0,stroke:#b8912f,color:#111
    class RC,RET,ST,GD,CA,IN,BR code
    class QY,EX llm
    class SDB,IDX store
```

의존 방향이 한쪽이다. `store.py`·`guard.py`·`calc.py` 는 아무것도 import 하지 않는
최하층이고, 순환 import 가 없다.

---

## 7. 확장 로드맵 — WoodDB 멀티에이전트

현재는 "질문 → 검색 → 답변"의 단일 파이프라인이다. 다음 단계는 OutlineMaker
(LangGraph) 구조를 계승한 멀티에이전트로, **핵심 전환은 "빈 칸을 정직하게
드러내고, 없는 자료는 다운로드 링크로 안내"** 하는 것이다.

```mermaid
flowchart TB
    START([사용자 요청]) --> SA["spec_analyst<br/>수종×물성 스펙 분해<br/>커버리지 계산(코드)"]
    SA --> SV["supervisor<br/>Task 배분 (LangGraph)<br/>1회차만 LLM · 이후 규칙"]
    SV -.->|"항상 먼저"| LD["local_db_agent<br/>내 인덱스 검색"]
    SV -.->|"빈 셀 존재"| PF["paper_finder<br/>OpenAlex·Unpaywall<br/><b>링크만, 다운로드 안 함</b>"]
    SV -.->|"자료 확보"| PE["property_extractor"]
    SV -.->|"검증"| ER["evidence_reviewer<br/>(opus급)"]
    SV -.->|"보고"| CM["communicator"]
    PF --> LD
    PE --> ER
    LD --> SA
    ER --> SA
    CM -.->|"계속"| SA
    CM -.->|"그만"| E([__end__])

    classDef agent fill:#c7d9d5,stroke:#47746d,color:#111
    class SA,SV,LD,PF,PE,ER,CM agent
```

| 지금 (v1) | 확장 (v2) |
|---|---|
| 고정 질의 7개로 DB 구축 | 커버리지 표가 빈 셀을 찾아 targeted 검색 |
| 자료는 사람이 폴더에 넣음 | paper_finder 가 OA 판정 후 **링크 제시** → 사람이 받아 넣음 |
| 단일 LLM 호출 체인 | supervisor 라우팅 + Task Literal 검증 (LangGraph) |
| 루프 없음 | supervisor_call_count·종료어 등 **코드가 쥐는 안전장치** |

---

## 8. 검증 현황

| 검증 | 방법 | 결과 |
|---|---|---|
| 계산 엔진 | 참조 계산기와 대조 (ρ=500, d=8) | 10개 값 전부 일치 |
| py↔JS 계산 일치 | 빌드 시 자동 검산, 다르면 빌드 중단 | 일치 |
| 검색 A/B | 같은 질문, 질의변환 ON/OFF | OFF: vector만 0.0164 → ON: 3경로 0.0774 |
| 챗 end-to-end | 실질문 3종 (논문·보고서·CLT) | 정확 인용 · 근거부족 정직 표명 · 6D 기준 |
| 가드레일 | 인젝션 샘플 주입 | 패턴 3종 탐지, PII 2건 마스킹 |
| 인용 검증 | 정상 인용 vs 지어낸 문장 | 전자 통과 · 후자 차단 |
