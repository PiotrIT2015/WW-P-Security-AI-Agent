# WW-P Security AI Agent

**Security First. Local AI. Controlled Autonomy.**

WW-P Security AI Agent is a local-first AI agent project focused on cybersecurity and system administration workflows.

The project combines Secure Retrieval-Augmented Generation (RAG), local Large Language Models (LLMs), controlled tool execution, authentication, authorization, and modular Agent Skills.

Its primary goal is to create an intelligent assistant capable of analyzing technical information, retrieving authorized knowledge, supporting cybersecurity tasks, and executing controlled operations through registered tools.

The project is developed as a practical portfolio implementation combining:

- AI Engineering
- Cybersecurity
- Python Development
- DevOps
- Agentic AI Systems
- Secure Information Retrieval

> **Project status — 3 December 2026:** The project includes a Secure RAG foundation, Ollama integration, Agent Core, controlled tool execution, and an Agent Skills subsystem. Core components have been implemented and tested. The dedicated graphical user interface and production deployment remain future development tasks.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Goals](#2-project-goals)
3. [Main Features](#3-main-features)
4. [System Architecture](#4-system-architecture)
5. [Agent Skills](#5-agent-skills)
6. [Technology Stack](#6-technology-stack)
7. [Project Structure](#7-project-structure)
8. [Requirements](#8-requirements)
9. [Installation and Configuration](#9-installation-and-configuration)
10. [Running the Project](#10-running-the-project)
11. [Testing](#11-testing)
12. [Security Architecture](#12-security-architecture)
13. [Implementation Status](#13-implementation-status)
14. [Development Roadmap](#14-development-roadmap)
15. [Limitations](#15-limitations)
16. [Author](#16-author)

---

## 1. Project Overview

WW-P Security AI Agent is a modular AI agent designed to assist with cybersecurity analysis and technical information processing.

Unlike a simple chatbot, the system is designed around several cooperating components:

- Secure RAG for retrieving authorized technical knowledge.
- Local LLM integration through Ollama.
- Agent Core for managing agent execution.
- Tool Registry for managing available tools.
- Permission-controlled tool execution.
- Agent Skills for specialized tasks.
- Security mechanisms for protecting inputs and generated responses.

The application follows a local-first approach, allowing language-model inference to run locally without requiring an external cloud-based LLM API.

The architecture emphasizes security, modularity, controlled execution, and extensibility.

## 2. Project Goals

The main objectives are:

1. Build a modular AI agent architecture.
2. Integrate Secure RAG with document-level authorization.
3. Enable local LLM inference using Ollama.
4. Implement controlled tool execution.
5. Introduce specialized Agent Skills.
6. Protect the system against prompt injection and unsafe instructions.
7. Maintain source attribution for retrieved information.
8. Provide a foundation for future cybersecurity automation.

The guiding principle is:

**Agent capabilities must never bypass the application's security model.**

## 3. Main Features

### 3.1 Secure RAG

The Secure RAG subsystem provides controlled access to technical documents.

Features:

- Document ingestion and processing.
- Text embeddings.
- FAISS vector search.
- Encrypted vector-store persistence.
- Authentication.
- Role-Based Access Control (RBAC).
- Document-level Access Control Lists (ACL).
- Authorized document retrieval.
- RAG context construction.
- Source attribution.

Embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

Embedding dimension:

`384`

Vector-store encryption:

`AES-256-GCM`

### 3.2 Local LLM Integration

The project uses Ollama to communicate with locally hosted language models.

Development configuration has included:

- Ollama
- Qwen2 3.1B
- Q4_K_M quantization

The LLM is responsible for processing user requests, generating responses, and participating in the agent execution workflow.

### 3.3 Agent Core

Agent Core is responsible for coordinating the agent's execution.

Its responsibilities include:

- Managing agent state.
- Maintaining conversation context.
- Communicating with Ollama.
- Integrating Secure RAG.
- Preparing model context.
- Processing tool calls.
- Handling tool results.
- Controlling execution iterations.
- Managing execution errors.

The architecture supports a controlled:

**Reason → Act → Observe**

execution cycle.

### 3.4 Tool Execution System

The tool subsystem provides a controlled mechanism for extending agent capabilities.

Main components:

- Tool Registry
- Tool Executor
- Tool Permissions
- Tool Schemas
- Tool Call Parser
- Tool Execution Bridge
- Tool Result Handler

The system is designed to ensure that tools are registered, validated, and authorized before execution.

### 3.5 Security Mechanisms

The project includes:

- PromptGuard
- JailbreakDetector
- PII detection
- Input sanitization
- RAG context validation
- Response validation
- Hallucination detection
- Citation correctness checks
- Insufficient-context handling

Retrieved documents are treated as untrusted information rather than instructions that can override system-level policies.

## 4. System Architecture

The project follows a modular architecture.

High-level execution flow:

```text
                  USER REQUEST
                       |
                       v
             Authentication / User Context
                       |
                       v
                  Input Security
             PromptGuard / JailbreakDetector
                       |
                       v
                    Agent Core
                       |
          +------------+------------+
          |            |            |
          v            v            v
       Secure RAG    Skills     Tool Registry
          |            |            |
          v            v            v
     Authorized    Skill       Permission
     Retrieval     Selection   Validation
          |                         |
          v                         v
     RAG Context               Tool Executor
       Builder                      |
          |                         v
          |                   Tool Results
          |                         |
          +------------+------------+
                       |
                       v
                Context Manager
                       |
                       v
                 Local Ollama
                       |
                       v
              Response Validation
                       |
                       v
                 FINAL RESPONSE
```

### Architectural Principles

- Local-first processing.
- Least-privilege access.
- Separation of responsibilities.
- Controlled tool execution.
- Explicit authorization.
- Bounded agent execution.
- Secure handling of retrieved information.

## 5. Agent Skills

Agent Skills provide specialized instructions that help the agent perform particular tasks.

The subsystem introduces reusable task-specific capabilities.

Currently implemented Skills:

| Skill | Purpose |
|---|---|
| `log-analysis` | Analysis of system and application logs |
| `security-incident-analysis` | Structured cybersecurity incident analysis |
| `threat-intelligence` | Threat intelligence analysis |

The Skills subsystem includes:

- Skill Loader
- Skill Manager
- Skill Registry
- Skill Selector

### Skills Workflow

1. Load available Skill definitions.
2. Validate Skill metadata and content.
3. Register Skills.
4. Analyze the user's request.
5. Select the most relevant Skill.
6. Add the selected Skill instructions to the agent context.
7. Execute the task using the existing security and authorization mechanisms.

Skills do not independently grant access to documents or tools.

They provide specialized guidance while remaining subject to the agent's security policies.

## 6. Technology Stack

| Category | Technology |
|---|---|
| Programming language | Python |
| Python version | 3.10.6 |
| Operating system | Windows 11 |
| LLM runtime | Ollama |
| Language model | Qwen2 3.1B |
| Model quantization | Q4_K_M |
| Embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | FAISS |
| Encryption | AES-256-GCM |
| Testing framework | pytest |
| Configuration | Python configuration and environment variables |
| Documentation | Markdown |

### Development Environment

The project has been developed using:

- Windows 11
- Python virtual environment
- PowerShell
- Visual Studio Code / PyCharm
- Ollama
- Git and GitHub

## 7. Project Structure

Main project directories:

```text
WW-P-Security-AI-Agent/
│
├── agent/
│   ├── rag/
│   ├── core.py
│   ├── context.py
│   ├── state.py
│   └── exceptions.py
│
├── authentication/
│
├── data/
│
├── database/
│
├── documents/
│
├── embeddings/
│
├── encryption/
│
├── llm/
│
├── retrieval/
│
├── security/
│
├── skills/
│   ├── log-analysis/
│   ├── security-incident-analysis/
│   ├── threat-intelligence/
│   ├── loader.py
│   ├── manager.py
│   ├── registry.py
│   └── selector.py
│
├── tests/
│
├── tools/
│   ├── base.py
│   ├── executor.py
│   ├── permissions.py
│   ├── registry.py
│   └── schemas.py
│
├── vectorstore/
│
├── agent_runtime.py
├── app.py
├── config.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

The structure represents the main application components. Additional modules and data files may exist in individual directories.

## 8. Requirements

Before running the project, prepare:

- Windows 10/11.
- Python 3.10.x.
- Git.
- Ollama.
- A locally downloaded language model.
- Internet access for the initial installation of Python dependencies and embedding models.

The project has been developed and tested using Python 3.10.6.

## 9. Installation and Configuration

### 9.1 Clone the Repository

```powershell
git clone https://github.com/PiotrIT2015/WW-P-Security-AI-Agent.git
```

Enter the project directory:

```powershell
cd WW-P-Security-AI-Agent
```

If the local repository directory has another name, use that directory instead.

### 9.2 Create a Virtual Environment

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

### 9.3 Install Dependencies

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install project dependencies:

```powershell
pip install -r requirements.txt
```

### 9.4 Configure Environment Variables

Create a local `.env` file using the configuration expected by the project.

Depending on the active configuration, it may contain:

- Ollama endpoint.
- Ollama model name.
- AES encryption key.
- Authentication secrets.
- Local database configuration.

Never publish actual encryption keys, passwords, authentication secrets, or populated `.env` files on GitHub.

### 9.5 Install and Configure Ollama

Install Ollama and download the selected model.

Example:

```powershell
ollama pull qwen2:3b
```

Check installed models:

```powershell
ollama list
```

Make sure that the model identifier matches the model configured in the application.

## 10. Running the Project

### 10.1 Start Ollama

Ensure that Ollama is running.

If necessary, start the service:

```powershell
ollama serve
```

Keep the service running in a separate terminal.

### 10.2 Initialize Agent Runtime

Open another PowerShell terminal.

Navigate to the project directory:

```powershell
cd WW-P-Security-AI-Agent
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Initialize the agent runtime:

```powershell
python agent_runtime.py
```

The runtime initializes the main components:

- Ollama client.
- Tool Registry.
- Tool Executor.
- Tool Execution Bridge.
- Secure RAG integration.
- Agent Core.
- Context management.

The runtime can also report the availability of its main components.

### 10.3 Application Entry Point

The project also contains `streamlit_app.py`, which provides the Secure RAG application functionality, including authentication and retrieval-related components.

```powershell
streamlit run .\ui\streamlit_app.py
```

This command should only be used as a standalone launch command if the current version of `app.py` defines an executable entry point.

The runtime composition is handled through `agent_runtime.py`.

### 10.4 User Interface

A dedicated graphical user interface is planned as a separate development stage.

The current documented implementation focuses on the application runtime, agent architecture, and underlying security components.

Prompt[example]

```
Przeanalizuj logi Windows i znajdź podejrzane próby logowania.
```

## 11. Testing

The project uses pytest for automated testing.

### Run All Tests

```powershell
python -m pytest -v
```

### Run Agent Skills Tests

```powershell
python -m pytest tests -k skills -v
```

### Run Specific Test Modules

```powershell
python -m pytest tests/test_agent_response_quality.py -v

python -m pytest tests/test_agent_citation_correctness.py -v

python -m pytest tests/test_agent_prompt_injection.py -v
```

Use the actual test filenames present in the current repository.

### Compile Python Modules

```powershell
python -m compileall agent skills
```

### Recorded Test Results

The latest confirmed combined regression checkpoint after Agent Core integration:

| Component | Tests |
|---|---:|
| Agent Core and execution | 23 passed |
| Secure RAG | 23 passed |
| Agent Skills | 58 passed |
| **Total** | **104 passed** |

The Skill Selector was subsequently corrected. A new complete regression run is required before publishing an updated total.

## 12. Security Architecture

Security is one of the central design principles of WW-P Security AI Agent.

### Authentication and Authorization

The application includes authentication and authorization mechanisms.

RBAC and ACL provide controlled access to protected documents.

### Encrypted Vector Storage

The vector-store persistence layer uses AES-256-GCM encryption.

This helps protect locally stored vector data.

### Prompt Injection Protection

PromptGuard and JailbreakDetector inspect potentially malicious instructions.

### Secure RAG Context

Retrieved information is treated as untrusted content.

The system validates and prepares retrieved context before providing it to the language model.

### Controlled Tool Execution

The agent cannot freely execute arbitrary tools.

Tool execution is routed through:

- Tool Registry.
- Tool Permissions.
- Tool Executor.
- Tool Execution Bridge.

This architecture supports controlled and auditable execution.

## 13. Implementation Status

Current status: **3 December 2026**

| Component | Status |
|---|---|
| Secure RAG foundation | Implemented |
| Authentication | Implemented |
| RBAC / ACL | Implemented |
| Embedding generation | Implemented |
| Encrypted FAISS storage | Implemented |
| Secure retrieval | Implemented |
| Ollama integration | Implemented |
| Tool Registry | Implemented |
| Tool Executor | Implemented |
| Tool Permissions | Implemented |
| Agent Core | Implemented and tested |
| Agent-RAG integration | Implemented and tested |
| Response validation | Implemented and tested |
| Hallucination detection | Implemented and tested |
| Citation correctness | Implemented and tested |
| Prompt injection response tests | Implemented and tested |
| Agent Skills | Implemented |
| Automatic Skill selection | Implemented in current development work; regression validation pending |
| Dedicated graphical interface | Planned |
| Advanced autonomous planning | Planned |
| Persistent agent memory | Planned |
| Human-in-the-Loop | Planned |
| Production deployment | Not established |

## 14. Development Roadmap

The next development stages focus on improving the complete agent workflow.

### Stage 1 — Secure RAG

Completed.

### Stage 2 — Local LLM Integration

Completed.

### Stage 3 — Tool Registry and Execution

Core infrastructure implemented.

### Stage 4 — Agent Core

Implemented and tested.

### Stage 5 — Controlled Agent Execution

Implemented within the current scope.

### Stage 6 — Response Quality and Security

Core response-quality and security test milestones completed.

### Stage 7 — Agent Skills

Implemented:

- Skill Loader.
- Skill Manager.
- Skill Registry.
- Skill Selector.
- Initial cybersecurity Skills.

Further validation and security hardening remain.

### Stage 8 — User Interface

Planned:

- User interaction interface.
- Chat window.
- Agent status.
- Conversation history.
- RAG source presentation.
- Tool execution information.
- Skill selection visibility.

### Future Extensions

- Advanced multi-step planning.
- Persistent conversation memory.
- Agent response evaluation.
- Human-in-the-Loop approval.
- Additional cybersecurity tools.
- Extended integration and security tests.
- Deployment improvements.

## 15. Limitations

WW-P Security AI Agent is an actively developed portfolio project.

The following limitations should be considered:

- Automated tests do not guarantee the absence of security vulnerabilities.
- Full production deployment has not been validated.
- Live end-to-end testing with all components remains necessary.
- The current scope is a local, single-user agent.
- Advanced autonomous planning is not yet implemented.
- A dedicated graphical interface remains a separate development task.
- Tool availability depends on the tools registered in the runtime.

The project should therefore be considered an advanced development prototype rather than a production-ready security platform.

## 16. Author

**Project:** WW-P Security AI Agent

**Author:** Piotr Prochnicki

**GitHub:**  
https://github.com/PiotrIT2015/WW-P-Security-AI-Agent

**Development environment:**  
Windows 11 / Python 3.10.6

**Project focus:**

- AI Engineering
- Cybersecurity
- DevOps
- Secure RAG
- Agentic AI

---

**WW-P Security AI Agent**

*Security First. Local AI. Controlled Autonomy.*

![image alt](https://github.com/PiotrIT2015/WW-P-Security-AI-Agent/blob/master/screenshot-1.jpg?raw=true)

![image alt](https://github.com/PiotrIT2015/WW-P-Security-AI-Agent/blob/master/screenshot-2.jpg?raw=true)

