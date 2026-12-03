# Interfejs Streamlit — WW-P Security AI Agent

## Co zawiera

- interfejs czatu Streamlit;
- logowanie przez istniejący mechanizm uwierzytelniania projektu;
- wyświetlanie identyfikatora użytkownika, ról i grup (jeśli są dostępne);
- zachowanie historii rozmowy w sesji przeglądarki;
- tworzenie nowej rozmowy i wylogowanie;
- panel stanu runtime i modelu;
- wyświetlanie statusu wykonania zwróconego przez `AgentCore.get_status()`;
- bezpośrednie wywołanie `AgentCore.run(user=..., prompt=..., conversation_id=...)`.

## Ważne: granica integracji

W przekazanym stanie projektu `AgentCore` ma znany interfejs:
`run(user, prompt, conversation_id=None) -> AgentState`.
Znany jest też starszy `app.py` z klasą `SecureRAGApplication`, ale to nie jest
fabryka całego runtime agenta. Nie należy zastępować `AgentCore` wywołaniem
`SecureRAGApplication.ask()`, ponieważ omijałoby to pętlę agenta i Tool Registry.

Dlatego interfejs korzysta z jawnego adaptera/fabryki runtime. To pozwala
zachować architekturę i nie zgadywać nazw klas adapterów narzędzi w repozytorium.

## Kontrakt wymagany od fabryki

Utwórz w katalogu głównym repozytorium plik `agent_runtime.py` z funkcją
`build_runtime()`. Funkcja ma zwracać obiekt udostępniający:

```python
class Runtime:
    model_name: str

    def authenticate(self, username: str, password: str):
        # Zwróć UserContext albo (UserContext, token).
        ...

    def run(self, *, user, prompt: str, conversation_id: str):
        # Przekaż wywołanie do:
        # self.agent.run(user=user, prompt=prompt,
        #                conversation_id=conversation_id)
        ...

    def health_check(self) -> dict:
        # Np. sprawdzenie OllamaClient.health_check().
        ...

    def get_status(self, state) -> dict:
        # Zwróć self.agent.get_status(state).
        ...
```

W `build_runtime()` należy zainicjalizować istniejące komponenty projektu:
1. `SecureRAGApplication` / istniejący menedżer uwierzytelniania;
2. `OllamaClient` z modelem ustawionym w konfiguracji projektu;
3. `ToolRegistry`, adapter rejestru, bridge wykonawczy i result handler;
4. `RAGAdapter` i `RAGContextBuilder` (jeżeli RAG ma być włączony);
5. `AgentCore` z powyższymi zależnościami.

Nie twórz drugiego, niezależnego systemu autoryzacji. `authenticate()` ma
zwracać oryginalny `UserContext` pochodzący z istniejącego mechanizmu
uwierzytelniania. `AgentCore` musi otrzymać ten sam kontekst użytkownika,
który jest używany przy Secure RAG.

## Instalacja i uruchomienie

Z katalogu głównego projektu, w aktywnym `venv`:

```powershell
python -m pip install "streamlit>=1.38,<2"
streamlit run ui/streamlit_app.py
```

Domyślnie interfejs szuka `agent_runtime:build_runtime`.

Jeśli fabryka ma inną nazwę:

```powershell
$env:WWP_AGENT_RUNTIME = "pakiet.modul:build_runtime"
streamlit run ui/streamlit_app.py
```

## Zasady bezpieczeństwa

- Nie zapisuj haseł w `st.session_state`.
- Nie wyświetlaj tokenów sesyjnych ani sekretów w interfejsie.
- Nie twórz testowego `UserContext` na stałe, jeśli dostępny jest system logowania.
- Nie omijaj RBAC/ACL przez bezpośrednie odpytywanie FAISS.
- Nie udostępniaj Streamlit poza localhost bez dodatkowego przeglądu bezpieczeństwa.
- Wrażliwe operacje narzędziowe powinny wymagać odrębnej kontroli i zatwierdzenia.

## Status

Pliki dostarczają kompletną warstwę UI, ale połączenie z rzeczywistym runtime
wymaga utworzenia `agent_runtime.py` zgodnie z kontraktem. Nie deklarujemy
jeszcze testu end-to-end ani działającej integracji, dopóki adapter nie zostanie
podłączony do aktualnych klas Tool Registry i AgentCore.
