# Achados

Só acrescentar. Cada entrada: o que é, como reproduzir, e a tarefa que o cobre (ou "sem tarefa").

## 2026-09-13 · coordenador

### N8 · `Policy(max_cost=)` por step não vê o gasto de flows aninhados → F08 (8g)

Um flow que herda o meter volta a ligá-lo ao span da raiz (`bind_meter(scope)` sem span), por isso
o span do step pai não contabiliza as chamadas do flow interno.

```
step que chama o LLM directamente   -> error='Cost exceeded limit 0.0001: cost 1.05'
step que corre um flow aninhado     -> error=None   (meter do run: 1.05)
```

### N9 · Campos de uso `null` na Anthropic rebentam o parse → F01

`_extract_usage` deixa passar `cache_creation_input_tokens=None`; `_parse_sdk_response` levanta
`TypeError` em `estimate_cost`, e `complete()` falha mesmo sem meter.

### N10 · Parâmetro positional-only torna a tool impossível de chamar → F07

`def square(x: int, /)` → schema `required=['x']`; execução →
`validation_error: got some positional-only arguments passed as keyword arguments: 'x'`.

### N3 (detalhe) · Negação a meio de uma vaga paralela → F08 (8f)

Se o step negado não for o primeiro da vaga, os irmãos anteriores entram no trace mas os seus
artefactos não entram no estado: trace e estado discordam.

## 2026-09-13 · worker-B

### `GateModify` de um gate anterior é descartado em tools com aprovação → sem tarefa (junto do F13)

O `ApprovalGate` corre sempre em último e devolve
`GateModify(args=decision.modified_args or dict(ctx.tool_call.input))`, ou seja, os argumentos
originais do modelo; o `ExecutionContext` é construído uma única vez, por isso nenhum gate vê as
modificações dos anteriores. Numa tool com `requires_approval=True`, um gate que estreita argumentos
é ignorado e o handler aprova os argumentos originais — precisamente nas tools perigosas.

```
gate ForceSafeTarget -> GateModify(target="staging"); handler aprova tudo
tool sem aprovação   -> 'deployed to staging'
tool com aprovação   -> 'deployed to prod'      (o handler viu {'target': 'prod'})
```

Proposta: encadear — cada gate recebe um `ExecutionContext` cujo `tool_call.input` são os argumentos
correntes (depois do último `GateModify`), e o `ApprovalGate` pede aprovação sobre esses.
`docs/safety.md` ("Custom gates", F17) descreve hoje o comportamento actual; mudar essa frase com a
correcção.

### `run_tools` levanta `KeyError` depois de já ter executado chamadas anteriores → sem tarefa

A verificação de tool desconhecida é feita chamada a chamada, logo antes de a executar. Numa
resposta `[send_email, does_not_exist]`, `send_email` corre (efeito lateral) e só depois sai o
`KeyError`; o `tool_result` da primeira perde-se. Igual com lista e com `ToolGroup` (o F04 manteve
a ordem).

```
list      -> KeyError "Unknown tool: 'does_not_exist'" | efeitos já feitos: ['a@example.com']
ToolGroup -> KeyError "Unknown tool: 'does_not_exist'" | efeitos já feitos: ['a@example.com']
```

Proposta: verificar todos os nomes da resposta antes de executar qualquer chamada.

### `TypeError` dentro do corpo de uma tool é classificado como argumento errado → F13

`_result_from_exception` converte qualquer `TypeError` em `validation_error` ("argument mismatch",
`retryable=False`), incluindo bugs internos da tool:

```
return "value: " + x  -> validation_error | Tool 'buggy' argument mismatch: can only concatenate str (not "int") to str
```

Proposta: com a validação do F13 antes da chamada, separar o erro de ligação de argumentos (p. ex.
`inspect.signature(fn).bind(...)` antes de chamar) de um `TypeError` levantado pela própria tool,
que passaria a `runtime_error`.

## 2026-09-13 · worker-C (transcrito pelo coordenador)

### C1 · Gemini rejeita `prefixItems` e `$defs`/`$ref` nos schemas de tools → F19

No `google-genai` 2.11.0, `types.Schema` tem `extra="forbid"`: `_tool_to_sdk` rebenta no cliente com
`pydantic.ValidationError` para `tuple[str, int]` (`prefixItems`) e modelos Pydantic aninhados
(`$defs`/`$ref`). Com o F12, `tuple[int, int] | str` (antes `string`) também rebenta.
Reprodução: `def f(pair: tuple[str, int])` → `_tool_to_sdk(prepare_tools([f])[0])`.

### C2 · Tipos desconhecidos viram `{"type": "string"}` → F13

Aliases PEP 695 (incluindo `type IdOrName = int | str`), `Any`, `object`, `date`, `Path` e classes
próprias passam a `string`. Com a validação do F13 isso seria imposto (`n=5` falharia; `Any`
rejeitaria objectos). Proposta: desembrulhar `TypeAliasType` (`__value__`); `Any`/`object` → `{}`; o
validador ignora schemas sem `type`/`anyOf`.

### C3 · Validação e `**kwargs` → F13

Com `**kwargs` fora do schema, "chave desconhecida → `validation_error`" partiria tools com `**kwargs`:
o validador tem de ver `VAR_KEYWORD` na assinatura. Em `anyOf`, manter o valor se já satisfaz um
ramo; coagir só se nenhum satisfizer.

### C4 · nanope: `allow_dangerous` não chega → sem tarefa (WIP)

`resolve_tools_with_limits` constrói `ToolGroup` sem `approval_handler`; `run_command`/`python_repl`
já davam `approval_denied` e, com o F11, as outras cinco também. `nanope/bbeh/_solvers.py` usa
`ToolGroup(..., python_repl)` sem handler. Nenhum teste de `tests/nanope` usa estas tools.

## 2026-09-13 · worker-E (transcrito pelo coordenador)

### O OpenAI não converte conteúdo não-string de mensagens `system()` → sem tarefa

`_openai._messages_to_sdk` envia cru o conteúdo de uma mensagem `system()` que seja lista (p.ex.
`CachePart`) e o SDK falha. Antes do F05 isto só acontecia sem `system=`; agora também com `system=`
(antes a mensagem era descartada em silêncio). Reprodução:
`_messages_to_sdk([{"role": "system", "content": [CachePart(content="A")]}, {"role": "user", "content": "x"}], system="B")`.


## 2026-09-13 · worker-D

### `_stream_sync` levanta itens que são excepções, mesmo produzidos como valor → sem tarefa

O consumidor trata qualquer item que seja instância de `BaseException` como erro da fonte e
levanta-o, por isso uma fonte que *produz* uma excepção como valor (sem a levantar) interrompe o
stream do lado síncrono; a via async entrega-a normalmente. Anterior a F15 e mantido tal como estava
(o canal de erros não tem envelope próprio). Nenhuma fonte actual (`LLM`, `Flow.iter`) produz
excepções como valor, daí a severidade baixa.

```
async def gen():
    yield ValueError("valor")
    yield "depois"

list(_stream_sync(lambda: gen()))  # -> ValueError('valor'); esperado [ValueError('valor'), 'depois']
```

## 2026-09-13 · coordenador (fecho)

### `_run_before`/`_run_after` ficaram só com testes → sem tarefa

Desde o F03, `core/_llm.py` já não usa os hooks síncronos de `core/_middleware.py`; só
`tests/test_middleware.py` chama `_run_before` e `_run_after`. Código morto privado, sem efeito para
utilizadores. Remover junto com os testes quando se mexer no middleware.

### `Any`/`object` continuam a gerar `{"type": "string"}` → sem tarefa (ver F13)

A validação do F13 não coage nem recusa `string`, por isso não parte chamadas. O schema continua a
dizer ao modelo que um parâmetro `Any` é texto. Mudar para `{}` exige confirmar que o Gemini aceita
propriedades sem tipo; com o F19 o recurso a `parameters_json_schema` torna isso mais seguro.

## 2026-09-13 · coordenador (resolução)

Resolvidos pela F21: C4 (nanope, incluindo o `research_center`, que o C4 não referia), o conteúdo
não-string de mensagens `system()` (worker-E), as excepções como valores no `_stream_sync`
(worker-D), `Any`/`object` descritos como `string`, e `_run_before`/`_run_after` mortos.

### `cache()` enviado como `repr` fora do Anthropic → F21

Em mensagens de utilizador, OpenAI, Gemini e xAI convertiam `CachePart` com `str(part)`, e o modelo
recebia `CachePart(content='…', ttl='ephemeral')`. O xAI fazia o mesmo com `DocumentPart`, bytes
incluídos. Reprodução: `_openai._messages_to_sdk([user(["a", cache("LONG")])])`.

## 2026-09-13 · revisão pós-implementação (F22)

### Parâmetro `Optional` sem default não pode ser omitido → sem tarefa

`infer_schema` tira de `required` um parâmetro `X | None` mesmo sem default; o modelo omite-o e a
chamada falha no binding com `validation_error "argument mismatch: missing a required argument"`.
Anterior ao plano (antes era `TypeError` na chamada). Opções: exigir parâmetros sem default, ou passar
`None` aos opcionais omitidos. Reprodução: `def find(q: int | None) -> str` chamado com `{}`.

### `functools.partial` em `ToolGroup` → sem tarefa

`ToolGroup(functools.partial(f, 1))` rebenta com `AttributeError: __name__` em `infer_schema`.

### `ApprovalDecision.approve(modified_args={})` ignorado → sem tarefa

`ApprovalGate._outcome` usa `decision.modified_args or ...`, logo um dict vazio mantém os argumentos
originais. Anterior ao plano.

### Gemini com declarações mistas numa `Tool` → por verificar ao vivo

Uma lista de tools em que umas vão por `parameters` e outras por `parameters_json_schema` gera uma
única `types.Tool`; não foi possível confirmar offline que a API aceita a mistura.


## 2026-09-13 · fornecedor Meta (M01)

### Chave da OpenAI enviada a um `base_url` remoto → sem tarefa

`LLM("modelo", base_url="https://gateway.example/v1")` sem `api_key=` cai no adaptador OpenAI e
`_resolve_key("OPENAI_API_KEY", ...)` envia a chave da OpenAI do ambiente para esse host. Com
`localhost` isso já não acontece. O `MetaProvider` usa só `MODEL_API_KEY`, mas o risco continua
para qualquer outro endpoint compatível com OpenAI. Anterior ao M01.

### `output_schema` Pydantic com `strict: true` no adaptador OpenAI → por verificar ao vivo

`_resolve_output_schema` gera `OutputSchema(strict=True)` com `model_json_schema()`, que não tem
`additionalProperties: false`; o adaptador OpenAI envia-o assim. A Meta recusa exactamente este caso
com 400 (verificado); a OpenAI documenta a mesma regra para `strict`, mas não foi confirmado ao vivo.

### `openai.APIConnectionError` não dá retry nem fallback → sem tarefa

Os adaptadores OpenAI e Meta deixam passar `openai.APIConnectionError`/`APITimeoutError`, que não
são `APIError`, `ConnectionError`, `OSError` nem `TimeoutError` (`PROVIDER_ERRORS` em `_llm.py`) e
não têm `status_code` para o `_retry.py`. Uma falha de rede não faz retry nem passa ao fallback.

### `@pytest.mark.timeout` não faz nada → sem tarefa

O marcador está registado no `pyproject.toml`, mas o `pytest-timeout` não está instalado; os
timeouts dos testes `live_api` são decorativos. O job de integração passou a ter 30 minutos.

### Seguimento (2026-09-13): sem testes reais no CI

A pedido do dono, o workflow `integration.yml` foi removido e o `ci.yml` corre `pytest -m "not
live_api"`; a nota acima sobre o job de integração com 30 minutos deixa de se aplicar.

## 2026-09-15 · coordenador (resolução, F23)

Resolvidos pela F23, todos com testes: `X | None` sem default omitido, `functools.partial` em
`ToolGroup`, `approve(modified_args={})`, chave da OpenAI em `base_url` remoto (agora exige
`api_key=`), `output_schema` Pydantic com `strict` no OpenAI (400 confirmado ao vivo e corrigido),
`APIConnectionError` sem retry nem fallback (OpenAI, Meta, Anthropic e Gemini) e
`@pytest.mark.timeout` sem efeito. Gemini com declarações mistas numa `Tool` foi verificado ao vivo
e funciona: não precisava de correcção.

## 2026-09-15 · abertura da frente C (coordenador)

Encontrados pelos agentes que escreveram as fichas C01–C09. O coordenador voltou a correr as
reproduções (sem rede, com SDKs simulados) ou confirmou no código e na documentação oficial, como se
indica em cada grupo.

**Reproduzidos pelo coordenador:**

### `ToolGroup` vazio é substituído → C02a

Um grupo vazio é falso (`__len__`), e `tools or ToolGroup()` troca-o por outro
(`toolkit/agents/_agent.py:56`). O mesmo `or` escolhe as tools de fase (`_plan_execute.py:60`,
`_reflexion.py:63`, `_llm_compiler.py:97`, `_self_discovery.py:85`, `_lats.py:114`): um
`executor_tools` vazio fica com as tools principais.

```
group = ToolGroup(approval_handler=h); Agent(ReasoningSpec(strategy="react"), llm, group); group.add(ping)
-> o LLM recebe outro grupo (len 0) e o modelo lê "Tool error [unknown_tool]: Unknown tool: 'ping'"
```

### `@tool(schema=)` com um JSON Schema completo corrompe a tool → C02b

`schema=` são overrides por parâmetro, mas `docs/tools.md:53` chama-lhe "override the inferred JSON
Schema".

```
@tool(schema={"type": "object", "properties": {"q": {"type": "string"}}})
-> properties = {"type": "object", "properties": {...}}, required = []
```

### Erro do adaptador a montar o pedido envenena o budget → sem tarefa

A operação de metering abre antes de o adaptador montar o pedido; um `ValueError` do adaptador
fica como chamada de custo desconhecido e, sob `max_cost`, a chamada seguinte é negada. O C05a só
move para antes do meter a verificação das server tools.

```
with budget_scope(BudgetPolicy(max_cost=5.0)):
    LLM("muse-spark-1.3").complete("q", tools=[t], tool_choice="required")  # ValueError
    LLM("muse-spark-1.3").complete("q")  # BudgetExceeded: a prior call could not be priced
# chamadas de rede: 0
```

### `reserve="strict"` não reserva o custo de tools com preço → C08c

`HeuristicEstimator` devolve uma reserva vazia para operações que não são LLM
(`toolkit/budget/_estimator.py:42-43`); `docs/safety.md:282` promete tectos rígidos com `strict`.

```
Pricer da app: 0,016 USD por chamada de tool; BudgetPolicy(max_cost=0.02, reserve="strict")
sequencial: executam 2 (0,032 USD) e só a 3.ª é negada · paralelo: executam 3 (0,048 USD)
```

### Server tools no fio: config descartada e formas inválidas → C05a

`web_search(max_uses=3, allowed_domains=[...])` e `code_execution()` saem assim:

```
anthropic [{"type": "web_search_20250305"}, {"type": "code_execution_20250522"}]
openai    [{"type": "web_search"}, {"type": "code_interpreter"}]
gemini    [{"google_search": {}}, {"code_execution": {}}]
meta      [{"type": "web_search"}] + UserWarning (code_execution descartado)
xai       NotImplementedError
```

Na Anthropic falta `name` (o SDK 0.116 marca-o `Required`); o `tools` do Chat Completions só aceita
`function`/`custom` no SDK `openai` 2.45 e a OpenAI documenta web search no Chat Completions só com
modelos de pesquisa. Os 400 esperados estão por confirmar ao vivo; `examples/25_server_tools.py` usa
este caminho.

### Com `max_cost`, uma server tool é negada antes de correr → C05a

```
BudgetPolicy(max_cost=5.0) + complete(tools=[web_search()])
-> BudgetExceeded "server tools have unmetered cost"; chamadas ao provider: 0
```

`docs/safety.md:275` diz que só o trabalho seguinte é negado. Na mesma reprodução, a Anthropic cola o
preâmbulo ao texto da resposta (`"I'll search.Claude Shannon…"`) e ignora os blocos de servidor.

### `stream_events()` perde `parsed` e `response_id` → C01a

```
OpenAI, output_schema: complete      parsed=Answer(answer=3) response_id='chatcmpl-1'
                       stream_events parsed=None             response_id=''
```

### Gemini em stream reenvia só o último chunk → C01a

`_gemini.py:634` guarda como `raw` o último chunk, e é esse que o histórico reenvia.

```
2 function calls em 2 chunks: complete reenvia [get_weather + assinatura, get_time]
                              stream_events reenvia [get_time]
```

Que o Gemini 3 recusa uma `functionCall` sem assinatura vem da documentação; não confirmado ao vivo.

### Stream sem usage fica com custo 0 conhecido → C01a

```
MeterScope, stream sem usage (gpt-4o): llm_calls=1 cost=0.0 unknown_cost_count=0
```

### Gemini separa resultados de tools consecutivos → sem tarefa

`_messages_to_sdk` põe cada `tool_result` num `Content` `user` próprio (`_gemini.py:153-154`), ao
contrário do que diz a docstring. Se a API aceita, está por confirmar ao vivo.

```
dois tool_result seguidos -> contents [('user', 1), ('model', 2), ('user', 1), ('user', 1)]
```

### `step_end` em falta quando `max_wall_s` é excedido → sem tarefa

O check de budget sai antes de emitir o evento (`toolkit/flow/_executor.py:356-359` sequencial,
`:434-437` vaga de um step); as vagas paralelas não são afectadas.

```
Flow(slow 0,1 s, next).iter(State(), budget_policy=BudgetPolicy(max_wall_s=0.05))
eventos: flow_start, step_start slow, policy_decision budget_exceeded, flow_end   (sem step_end)
trace: ['slow', 'budget_exceeded']; estado slow_done=True
```

### `csv_read` lê qualquer ficheiro sem aprovação → sem tarefa

`toolkit.tools.csv_read` é `@tool` nu (`toolkit/tools/_json.py:63-78`): `risk_level="low"`, sem
aprovação e fora de `dangerous`, contra "safe-by-default" do `AGENTS.md`.

```
ToolGroup(csv_read), sem approval_handler, path=<ficheiro de chave> -> ok=True e o conteúdo da chave
```

### Leituras sem limite em linhas longas → sem tarefa

```
read_file(f), ficheiro de 2 MB numa só linha      -> 2 000 000 caracteres
search_files(dir, "var a", max_results=1)          -> 2 000 041 caracteres
```

`read_file` também carrega o ficheiro inteiro antes de cortar linhas.

### `list_directory` levanta com certos `pattern` → sem tarefa (menor)

`pattern="/etc/*"` → `NotImplementedError`; `pattern=""` → `ValueError`. Pelo executor viram
`runtime_error`, mas a convenção das tools é devolver strings.

### Risco: `_inline_local_refs` é exponencial → C02e

Um schema de 1 926 bytes com 18 níveis de `$ref` duplos expande para 17,3 MB em 1,39 s. Hoje só
chega lá quem escreve o schema; com schemas de servidores MCP (C03) passa a ser entrada não confiável.

**Confirmados no código e na documentação oficial, sem chamada ao vivo:**

### `thinking=True` no Anthropic falha nos modelos actuais → sem tarefa

`_build_thinking_param` envia sempre `{"type": "enabled", "budget_tokens": N}`
(`core/_providers/_anthropic.py:238-252`) e nunca `adaptive`. A documentação da Anthropic diz que
`budget_tokens` é recusado com 400 em Fable 5/5.1, Opus 5/4.8/4.7 e Sonnet 5 (usar
`{"type": "adaptive"}` com `output_config.effort`). Nos modelos anteriores exige
`budget_tokens < max_tokens`, e o toolkit põe 10 000 (`_providers/_base.py:27`) contra
`max_tokens=4096` por omissão (`core/_llm.py:506`). A matriz de compatibilidade nunca testou thinking
na Anthropic.

### `tool_choice="required"` recusado no Fable 5.1 → sem tarefa

O adaptador envia `{"type": "any"}` (`_anthropic.py:544`); o Fable 5.1 e o Mythos 5.1 recusam `any` e
`tool` com 400, segundo a documentação da Anthropic.

### Preço do `claude-fable-5-1` herdado por prefixo → sem tarefa

`_default_pricing.toml` não tem `[claude-fable-5-1]`; o prefixo dá `[claude-fable-5]` com
`cache_read = 1.0`, e a tarifa publicada do Fable 5.1 é 0,25 USD/MTok. O `claude-mythos-5-1` herda do
Mythos 5; a documentação ainda não fixa a tarifa de cache da 5.1.

### Deriva do `AGENTS.md` → sem tarefa

`AGENTS.md:78` diz que o structured output da Anthropic cai para o prompt automaticamente; o código
só o faz com `structured_output_mode="prompt"` (`_anthropic.py:520-525`). A lista de prefixos do
`AGENTS.md` não tem `chat-` (`core/_providers/__init__.py:21`).

### Comentário do xAI desactualizado → sem tarefa (fora do âmbito do C05)

`_xai.py:408-416` diz que o `xai-sdk` não tem server tools; a 1.17.0 instalada tem
`xai_sdk.tools.web_search`, `x_search` e `code_execution`.

## 2026-09-17 · coordenador

### Qualquer chamada LLM falhada fica com custo desconhecido e, sob tecto de custo, mata o run → sem tarefa (impeditivo)

Alarga o achado "Erro do adaptador a montar o pedido envenena o budget" (2026-09-15): não é só o erro
do adaptador. `MeterStore.fail()` atribui `Cost.unknown("operation did not settle")` a toda a
operação `llm` que não liquida (`core/_metering/_store.py:156-160`), seja qual for a causa: resposta
de erro do fornecedor (429, 5xx, 4xx — não facturada), falha de rede, timeout, cancelamento ou erro
local antes de qualquer I/O. Os dois consumidores de `unknown_cost_count` fecham a porta a seguir:
`BudgetController._exceeds` com `unpriced="fail_closed"`, que é o valor por omissão
(`toolkit/budget/_controller.py:102-108`), e o tecto por step (`core/_step_engine.py:212`). Como cada
tentativa é uma operação, a tentativa seguinte do retry e o primeiro fallback já são negados.

Reproduções do coordenador (provider falso, sem rede, `BudgetPolicy(max_cost=5.0)`):

```
503 e depois ok, retry=2           -> BudgetExceeded após 1 chamada ao provider (o retry é negado)
429 e depois ok, retry=2           -> idem
primário 503, fallback configurado -> BudgetExceeded; o fallback nunca é chamado
ConnectionError e depois ok        -> BudgetExceeded
timeout de quem chama, nova chamada -> BudgetExceeded
ValueError do adaptador, nova chamada -> BudgetExceeded
sem tecto, ou unpriced="allow"     -> o retry funciona (unknown_cost_count=1)
Step com Policy(max_cost=1.0), 503 e retry com sucesso (custo real 0,0006 USD)
                                   -> "Cost exceeded limit 1.0: a call could not be priced (fail-closed)"
```

O desenho original (`docs/internal/metering-plan.md:135-137`) fixou "llm falhado → Unknown" sem
distinguir tipos de falha, e a matriz de testes prevista cruza `max_cost` × Known/Unknown ×
fail_closed/allow, mas nunca falha × retry/fallback × tecto. Contorno: `unpriced="allow"`, que também
deixa passar modelos sem preço e server tools. Afecta qualquer app com um tecto de custo: um 429
passageiro termina o run com `BudgetExceeded`.

## 2026-09-17 · investigação das causas (coordenador e cinco agentes de leitura)

Base de `docs/internal/hardening-plan.md`, que agrupa estes achados e os de 2026-09-15 por causa.
Os scripts estão em `blackboard/prototypes/2026-09-hardening/`. Nenhum tem tarefa ainda.

**Verificados pelo coordenador (código lido ou reprodução corrida):**

### Gemini nunca junta os resultados de tools e não devolve o `id`

`_messages_to_sdk` chama `_flush_fn_responses()` à entrada de cada `tool_result`
(`core/_providers/_gemini.py:156`), por isso cada resultado sai num `Content` `user` próprio, ao
contrário da docstring (`:138-140`). A `FunctionResponse` é construída sem `id` (`:175-178`); o
Gemini 3 dá um `id` por `functionCall` e pede o mesmo `id` na resposta. A única forma documentada é um
`Content` com todas as respostas; o 400 "number of function response parts…" está por confirmar ao
vivo (um pedido num modelo 2.5).

### O 529 da Anthropic não é repetido

`RetryConfig.retry_on_status` é `(429, 500, 502, 503, 504)` (`core/_retry.py:23`); `overloaded_error`
(529) é o erro transitório típico da Anthropic e propaga à primeira.

### `mediawiki_*` deixam o modelo escolher o host, no namespace seguro

`_valid_api_url` só exige `https`, um netloc e um caminho acabado em `api.php`
(`toolkit/tools/_mediawiki.py:276-278`). Com `ToolGroup(mediawiki_search)` sem handler,
`api_url="https://169.254.169.254/api.php"` → o pedido é tentado; a política é a por omissão
(`capability=None`, sem aprovação).

### `ip_lookup` usa `http://` e revela o IP da máquina

`ip=""` → pedido a `http://ip-api.com/json/?fields=…` (`toolkit/tools/_geo.py:192-205`): devolve IP
público, ISP e localização do anfitrião. O `ip` é interpolado sem `quote`.

### `math_eval("9**9**9")` não termina

Ainda a correr ao fim de 4 s (morto pelo teste). O executor não tem timeout por tool
(`core/_tools/_executor.py:101-113`); uma tool síncrona presa ocupa uma thread de `to_thread` sem fim.
`regex_search` com `(a+)+$` tem o mesmo efeito (reprodução do agente).

### Bloco `document` da Anthropic leva `name`; o SDK só tem `title`

`core/_providers/_anthropic.py:112-113` envia `block["name"]`; `DocumentBlockParam` tem
`cache_control, citations, context, source, title, type`. `tests/test_anthropic_provider.py:1117`
afirma `name`: o teste fixa o erro.

### O preço por prefixo dá preços errados a modelos sem entrada

Não é só o Fable 5.1. `pricing.get()` casa pelo prefixo mais longo (`core/_pricing.py:107-119`):

```
o3-pro -> [o3] 2/8 USD (o publicado é 20/80)      gpt-4o-audio-preview -> [gpt-4o]
o3-deep-research -> [o3]                          gemini-2.5-flash-image -> [gemini-2.5-flash]
gpt-5-codex -> [gpt-5]                            grok-4.6-mini -> [grok-4.6]
```

Um custo "conhecido" errado passa por baixo do `fail_closed`.

### Regras por modelo: o ramo por omissão é o antigo

Anthropic `_TEMPERATURE_DEPRECATED_PREFIXES` e thinking (`_anthropic.py:54-62`, `:238-252`), OpenAI
`_MAX_COMPLETION_TOKEN_PREFIXES` (`_openai.py:60-61`), Gemini `model.startswith("gemini-3")`
(`_gemini.py:256`): os modelos novos entram por lista e tudo o resto recebe a forma antiga. Cada
geração nova parte até alguém editar a lista (foi o que aconteceu ao thinking do Claude).

### O Gemini muda de pilha HTTP conforme os extras instalados

O `google-genai` usa `aiohttp` sempre que é importável (`_api_client.py:74-78`, `_use_aiohttp`), e o
`xai-sdk` instala-o. Nessa pilha o SDK reenvia o pedido por conta própria em erros de ligação
(reprodução do agente: um `complete()` → 2 pedidos), fora do `retry_options` e do meter.
`HttpOptions.httpx_async_client` permite fixar a pilha.

### O xAI ignora `timeout`, mas o SDK aceita-o

`_xai.py:321-325` avisa que não é suportado; `xai_sdk.AsyncClient.__init__` tem `timeout` e o valor
por omissão do SDK são 27 minutos.

### Cancelar à espera do `inference_limit` conta como chamada iniciada

`op.mark_started()` corre antes de `async with inference_slot()` (`core/_llm.py:677,682`): uma
chamada cancelada na fila fica iniciada e com custo desconhecido sem nunca ter saído.

**Reproduzidos pelos agentes (não repetidos pelo coordenador):**

### Erros de transporte a meio de um stream escapam sem mapeamento

Anthropic, OpenAI e Meta deixam sair `httpx.RemoteProtocolError`/`ReadError`/`ReadTimeout` crus (os
SDKs só embrulham erros de `send()`); não são `OSError`, por isso ficam fora de `PROVIDER_ERRORS`:
sem retry nem fallback. No OpenAI, `data: {error}` dentro do stream deixa sair `openai.APIError` cru.
Na Anthropic, o evento `error` vira `APIError(status_code=200)`. Meta e xAI inventam 5xx depois de um
HTTP 200: o código de estado não chega para classificar uma falha.

### Validação local do SDK dentro da chamada aguardada

`anthropic`: `ValueError("Streaming is required…")` com `max_tokens` grande; `anthropic`/`openai`:
`TypeError` de JSON com um `set` no input; `google-genai`: `ValueError('contents are required.')`.
Nada saiu para a rede, mas a operação já está iniciada. Um `ValueError` cru tanto pode querer dizer
"nada foi enviado" como "a resposta cobrada não se leu" (HTTP 200 com corpo não-JSON).

### xAI: `tool_choice` com nome de tool rebenta no SDK real

O adaptador envia um dict ao estilo OpenAI; `xai_sdk…chat.create()` levanta `ValueError: Protocol
message ToolChoice has no "type" field` (o SDK quer `required_tool(name)`). O mock dos testes esconde
o `create()` real.

### Gemini 3: `thinking_effort="xhigh"`/`"max"` só dá aviso

O SDK avisa `xhigh is not a valid ThinkingLevel` e o pedido segue.

### Anthropic: um `user` por `tool_result`

A documentação de parallel tool use chama a esta forma "Wrong": não dá erro (a API junta turnos do
mesmo papel), mas reduz as chamadas paralelas nos turnos seguintes.

### Tools: nenhum limite central

0 de 49 leituras de rede têm limite de bytes; o `urllib` segue redirects para outro host (https →
http incluído); não há helper HTTP comum (36 helpers privados em 32 módulos, 11 `urlopen` inline);
nenhum limite de saída no executor nem nos flows (5 MB chegam ao modelo); tectos sem grampo
(`http_get(max_chars=-1)` → 3 MB; `wikipedia_article(max_chars=-1)` → 2 MB); 12 tools levantam com
argumentos hostis e 90 com corpos JSON de forma inesperada; `..` chega ao caminho em `country_info`,
`define_word` e `europe_pmc_citations`; as 125 tools seguras têm todas `capability=None`; as três
`youtube_*` usam `youtube_transcript_api` e `requests` (não são stdlib-only).

### Testes: só a Meta cobre tool calls paralelas com reenvio

Nenhum teste de Anthropic, OpenAI, Gemini ou xAI reenvia um histórico com duas chamadas paralelas.
`test_stream_retry_meters_every_physical_attempt` (`tests/test_llm_metering.py:279-319`) afirma
`unknown_cost_count == 1` depois de um 500: fixa o comportamento do achado impeditivo.

## 2026-09-17 · revisões externas verificadas pelo coordenador

Duas revisões de outros modelos, pedidas pelo dono. As métricas e as duplicações que apontam
reproduzem-se todas (174 ficheiros, 40 859 linhas, 1929 funções, radon: `_eval_expr` 84, `_run_dag`
48, `_validate_manifest` 36, `_run_attempts` 33; 54 janelas de 8 linhas duplicadas entre
`core/graph/_store.py` e `toolkit/memory/graph/_store.py`; 2979 testes e 89% de cobertura sem
`nanope`). Uma delas chegou sozinha ao achado impeditivo (tecto de custo × retry). Os quatro bugs
abaixo são novos; reprodução em `blackboard/prototypes/2026-09-hardening/external_review_probes.py`.
A dívida de manutenção que apontam está na secção 10 de `docs/internal/hardening-plan.md`.

### `LLM(fallback=outro)` esvazia a cadeia de fallbacks de `outro` → corrigido, confirmado a 2026-12-23

`_normalize_fallbacks` achata a cadeia aninhada e limpa `_fallbacks` e `_owned_fallbacks` do objecto
recebido (`core/_llm.py:121-127`; a docstring avisa, mas o efeito é num objecto do utilizador).

```
b = LLM("claude-sonnet-4-6", fallback=c)   -> b tem 1 fallback
a = LLM("claude-opus-5", fallback=b)       -> b passa a ter 0; usado sozinho, b já não recua para c
```

### A validação aceita `None` num parâmetro obrigatório e não valida elementos de listas → corrigido, confirmado a 2026-12-23

```
def typed(value: int, items: list[int])
{"value": None, "items": ["wrong"]} -> ok=True, a função recebe value=None items=['wrong']
{"value": "x",  "items": [1]}       -> validation_error (como esperado)
```

D7 deixou arrays e objectos intactos de propósito; o `None` num `integer` não anulável não foi
decisão (`core/_tools/_validation.py:143-173`).

### `ReasoningSpec.from_mapping` descarta em silêncio o que não reconhece → corrigido, confirmado a 2026-12-23

API documentada (`docs/agents.md:284`). `{"policy": {"timeout": 1}}` → `policy=None`;
`{"output_schema": 123}` → `None`; chave desconhecida → ignorada (`toolkit/agents/_spec.py:42-70`).
É o mesmo género do achado G da primeira revisão: configuração declarada que fica inerte sem aviso.

### Imutabilidade só à superfície → sem tarefa (decisão de contrato)

`State.snapshot()` diz "Immutable copy" mas partilha os valores (`core/_state.py:159-166`): um step
que faça `snapshot["items"].append(...)` altera o estado sem passar por `Result.artifacts` nem pelo
merge. O mesmo step comporta-se de duas maneiras (verificado): numa vaga paralela a escrita in-place
perde-se sem aviso, porque cada irmão corre sobre um `fork()` com deep copy; em modo sequencial e nas
vagas de um step fica no estado e o step seguinte vê-a. `ReasoningSpec(frozen=True).knobs` é um
`dict` mutável. Cópias profundas por
step trariam de volta o custo quadrático medido em N7: a correcção é de contrato (vista só de
leitura documentada, congelar à entrada onde é barato), não cópias defensivas em todo o lado.

## 2026-09-17 · coordenador (F24)

### Tentativas falhadas de fallbacks intermédios não ficam em `Response.attempts` → sem tarefa

No caminho `complete`, `_try_fallbacks` só junta as tentativas do fallback que teve sucesso
(`attempts.extend(response.attempts)`); as de um fallback que falhou perdem-se com a excepção. Com
A → B (falha) → C (ok), `attempts` dá `[A, C]`. O caminho de stream regista-as. Pertence à pipeline
de tentativa única do plano de robustez.

## 2026-09-18 · R01 (F25.2)

### `ip_lookup`: transporte HTTP gratuito continua pendente

Recusados IPs vazios e inválidos antes de I/O. Mantém-se o endpoint HTTP explicitamente previsto pela F25: a passagem a HTTPS exige escolher outro serviço ou plano e pertence ao refactor de tools. Não houve rede nem verificação externa; o estado do endpoint não foi inferido.

## 2026-09-18 · SDK Anthropic 1.6.0 já não aceita temperature (R02)

- **Reprodução local:** `uv run python -c 'import inspect, anthropic; print(anthropic.__version__); print(inspect.signature(anthropic.resources.messages.AsyncMessages.create))'` mostra 1.6.0 sem temperature. LLM injecta por omissão temperature=0.0; complete e ambos os streams dão `TypeError: AsyncMessages.create() got an unexpected keyword argument 'temperature'`, antes de sair qualquer pedido ao servidor falso dos protótipos. Os mocks de SDK antigos aceitam kwargs arbitrários e ocultam o desvio.
- **Âmbito:** migração de parâmetros/capacidades do adaptador, explicitamente R02; não se alterou o adaptador nesta fase. Os 7 casos locais Anthropic da R01 retiram o default apenas na fixture, para medir os erros de transporte/HTTP de um pedido válido. Os 7 casos OpenAI não precisam dessa adaptação.
- **Consequência:** não afirmar que o percurso real Anthropic com defaults já funciona; R02 deve acrescentar prova de pedido por omissão no SDK instalado e corrigir a preparação.

## 2026-09-18 · R01, verificação independente (Claude)

### Um tecto por step sem `BudgetPolicy` continua a falhar depois de um 5xx → decisão do dono (R02)

O protótipo `meter/step_cap.py`, que é a reprodução da linha "Step com `Policy(max_cost=1.0)`" do
achado impeditivo de 2026-09-17, corre sem `BudgetPolicy` e continua vermelho depois da R01:

```
uv run python blackboard/prototypes/2026-09-hardening/meter/step_cap.py
provider calls: 2 | step error: Cost exceeded limit 1.0: a call could not be priced (fail-closed)
```

Com `flow.run(State(), budget_policy=BudgetPolicy(max_cost=5.0))`, soft ou strict, o step passa
(`cost_at_most=0.062067`). É o contrato que a ficha R01 fixou ("sem controller não há tecto") e que
`docs/safety.md` documenta. A D20 diz, no entanto, "o resto fica incerto com tecto", sem condição.
O tecto de uma falha indeterminada é um facto do pedido (preço do modelo × entrada + `max_tokens`),
não uma opinião do controller: com a D16 (sob um meter, todo o modelo tem preço), o core pode
calculá-lo sempre, e o desconhecido sem tecto fica reduzido às server tools. Proposta para a R02: o
estimador do pior caso passa para o core, é a casa única do tecto de falha e da reserva estrita, e
desaparece o `Protocol` `FailureBoundController` (`core/_metering/_admission.py`).

## 2026-09-18 · resolução antes do push (Claude, a pedido do dono)

### `anthropic` 1.6.0 e `temperature` → resolvido

`temperature`, `top_p` e `top_k` vão em `extra_body`, a via documentada para o SDK 1.x, e uma só
função (`_sampling_body` em `core/_providers/_anthropic.py`) decide o que segue: tira a `temperature`
nos modelos que a recusam e com thinking ligado, como antes. Prova com o SDK real no servidor falso
em loopback: os sete ensaios Anthropic de `tests/integration/test_attempts_local_sdk.py` correm com
o `temperature=0.0` por omissão, sem o contorno da fixture, e afirmam que ele chega ao corpo do
pedido; antes da correcção falhavam com `TypeError`. Os testes unitários passam a ligar os kwargs à
assinatura instalada do SDK. Falta a verificação ao vivo: não há créditos Anthropic.

## 2026-09-18 · R02 (Claude)

### Os resultados de batch são preçados à tarifa normal → corrigido, confirmado a 2026-12-23

`OpenAIProvider._parse_batch_response` e `AnthropicProvider.batch_results` calculam
`Response.cost` com `_estimate_response_cost(model, usage)`, que nunca passa `is_batch=True`: o custo
de um resultado de batch sai com a tarifa normal, o dobro da de batch nos dois fornecedores
(`batch_input`/`batch_output` estão na tabela). Reprodução: um resultado de batch do `gpt-4o` com
1000 tokens de entrada dá `cost == 0.0025` em vez de `0.00125`. O meter não é afectado (o batch não
passa pelo meter). Não corrigido na R02 para não alargar o âmbito.

### Um `LLM` para um modelo Grok não se constrói depois de um `asyncio.run` → corrigido, confirmado a 2026-12-23

`XAIProvider` constrói o `xai_sdk.AsyncClient` no construtor (`LoopAwareClientCache._install_client`
chama a fábrica logo), e o canal `grpc.aio` pede `asyncio.get_event_loop()`. Num programa síncrono
que já correu um `asyncio.run(...)`, a política ficou sem loop e `LLM("grok-4.6", api_key=...)`
levanta `RuntimeError: There is no current event loop in thread 'MainThread'` (reproduzido: num
processo novo constrói; depois de `asyncio.run(asyncio.sleep(0))`, rebenta). Os outros adaptadores
não sofrem (os clientes `httpx`/`httpx2` não pedem loop). A correcção natural é construir o cliente
só no primeiro acesso ao `_client`, mas muda o sítio onde aparecem os erros de construção dos cinco
adaptadores: fica para decisão, fora da R02.

### O adaptador xAI larga imagens que os modelos Grok aceitam → resolvido na A13 (G-39)

`_xai._user_text` avisa "xAI does not support image input" e larga a imagem, mas as páginas dos
modelos dão `text, image → text` ao `grok-4.6`, `grok-4.5`, `grok-4.3`, `grok-4.20-*` e
`grok-build-0.1` (https://docs.x.ai/developers/models/grok-4.6, 2026-09-18), e o SDK tem
`chat.image(...)`. É uma funcionalidade em falta, não um erro de fio; o aviso diz mais do que é
verdade. Fora do âmbito da R02 (catálogo e capacidades: C06).

### OpenAI: `thinking_effort` sem `thinking=True` perde-se em silêncio → sem tarefa

Nos outros quatro adaptadores o esforço aplica-se sozinho (D13, D25; a Anthropic manda-o em
`output_config.effort`, o Gemini como nível ou orçamento), mas o `OpenAIProvider._reasoning` sai
logo quando `thinking` é falso: `LLM("gpt-5.4").complete(..., thinking_effort="low")` envia o pedido
sem `reasoning_effort` e sem aviso, e o modelo raciocina com o esforço por omissão
(https://developers.openai.com/api/docs/models/gpt-5.2: os GPT-5 raciocinam sem pedir).
Reprodução: `prepare(OpenAIProvider("gpt-5.4", "k"), [user("hi")], thinking_effort="low").params`
não tem `reasoning_effort`. Encontrado ao documentar o thinking por fornecedor (passo 6); o passo
do OpenAI já estava fechado, e alinhar muda o fio de quem hoje passa um esforço sem `thinking`:
fica para decisão do dono. Documentado em `docs/llm.md` tal como está.

## 2026-09-18 · R02 concluída (Claude): achados fechados

Cada um com a prova na secção da ficha `tasks/R02-providers.md` indicada; nada foi verificado ao
vivo (comandos no relatório final da ficha).

- "Erro do adaptador a montar o pedido envenena o budget" → resolvido no passo 2 (o `prepare`
  corre antes de qualquer admissão).
- "`stream_events()` perde `parsed` e `response_id`", "Gemini em stream reenvia só o último chunk"
  e "Stream sem usage fica com custo 0 conhecido" → resolvidos nos passos 2 e 3 (uma montagem;
  `raw` com todas as partes; sem usage, custo desconhecido). O resto do C01a não mudou.
- "Server tools no fio: config descartada e formas inválidas" → as formas ficam certas (Anthropic
  com `name` e versões actuais; OpenAI e xAI recusam) e a config levanta `RequestError` em vez de
  se perder; suportá-la continua no C05a.
- "Gemini separa resultados de tools consecutivos" e "Gemini nunca junta os resultados de tools e
  não devolve o `id`" → resolvidos no passo 3 (Gemini); a nota "Known issue" espera a prova ao vivo.
- "`thinking=True` no Anthropic falha nos modelos actuais", "`tool_choice="required"` recusado no
  Fable 5.1" e "Anthropic: um `user` por `tool_result`" → resolvidos no passo 3 (Anthropic).
- "Preço do `claude-fable-5-1` herdado por prefixo", "O preço por prefixo dá preços errados a
  modelos sem entrada" e "Regras por modelo: o ramo por omissão é o antigo" → resolvidos nos
  passos 1 e 3 (preço por id exacto; perfis com a geração actual por omissão).
- "Comentário do xAI desactualizado" e "xAI: `tool_choice` com nome de tool rebenta no SDK real" →
  resolvidos no passo 3 (xAI).
- "O Gemini muda de pilha HTTP conforme os extras instalados" e "Gemini 3:
  `thinking_effort="xhigh"`/`"max"` só dá aviso" → resolvidos no passo 3 (Gemini).
- "Erros de transporte a meio de um stream escapam sem mapeamento" e "Validação local do SDK dentro
  da chamada aguardada" → resolvidos nos passos 2 e 3 (mapeador por passo do stream; marcador de
  despacho, D24).
- "Testes: só a Meta cobre tool calls paralelas com reenvio" → os cinco adaptadores têm o contrato
  de conversa (`tests/test_provider_conversations.py`) e testes ao vivo preparados.
- Continua aberto: "Um tecto por step sem `BudgetPolicy` continua a falhar depois de um 5xx" espera
  a decisão do dono; a ficha da R02 não o incluía e não foi tocado.

## 2026-09-18 · R03 (Claude)

### `regex_search`: o backtracking polinomial continua possível → decisão do dono

Um match de regex corre em C com o GIL preso: nem o timeout do executor nem o `pytest-timeout`
o param (medido em `scratchpad/gil_probe.py`: `re.search("(a+)+$", "a"*32+"!")` numa thread
congelou o event loop 60 s sem um tick). A R03 recusa à entrada as formas exponenciais (grupo
repetido com quantificador ou alternativa lá dentro, referências para trás), o padrão acima de 500
caracteres e o texto acima de 20 000. Fica o custo polinomial: um quantificador sem limite é
quadrático (`\w+x` em 20 000 caracteres: 0,83 s) e dois seguidos que apanham os mesmos caracteres
são cúbicos (`.*.*x`: 1000 caracteres 0,15 s, 2000 caracteres 1,07 s; em 20 000, por extrapolação,
cerca de 18 min com o processo parado). Reprodução: `regex_search("a" * 20_000, ".*.*x")`. Com o
`re` da stdlib não há regra estática simples que o evite sem recusar padrões comuns
(`\w+@\w+\.\w+`). Opções: passar a tool para `dangerous` (aprovação), baixar o texto para uns 2000
caracteres, ou um motor linear (dependência nova). A ficha pedia guardas de tamanho; ficou isso e o
risco fica aqui para o dono decidir.

### `pdb_ligands` faz um pedido por entidade, sem tecto → corrigido, confirmado a 2026-12-23

`pdb_ligands` pede a entrada e depois um `nonpolymer_entity` por cada id que ela lista
(`toolkit/tools/_pdb.py:84-88`), em série e sem limite: uma entrada com cem ligandos são cento e um
pedidos (cada um com prazo de 20 s; o executor corta a chamada aos 120 s). Já era assim antes da
migração para `_http`; o agente que migrou o módulo assinalou-o. Correcção provável: um tecto de
entidades, com nota no texto.

### arXiv: o intervalo de 3 s que a API pede não é respeitado → corrigido, confirmado a 2026-12-23

Os termos de uso pedem "no more than one request every three seconds", numa só ligação de cada
vez (https://info.arxiv.org/help/api/tou.html, 2026-09-18). O módulo
`_arxiv` nunca teve throttle; com `_http` basta `min_interval_s=3.0` no seu `Api`. Não mudado na
R03 para não alargar o âmbito (a ficha pedia migrar os throttles que existiam).

### `uniprot_search` talvez peça um caminho que não é o de pesquisa → por verificar ao vivo

A pesquisa vai para `https://rest.uniprot.org/uniprotkb?query=…` (já antes da R03; a migração
manteve o fio). O agente que migrou o módulo lembra que o endpoint documentado é
`/uniprotkb/search?query=…`. Não confirmado: as páginas de ajuda e o Swagger da UniProt só
carregam com JavaScript e a R03 não faz pedidos à API. Verificação do dono:
`curl -s "https://rest.uniprot.org/uniprotkb?query=insulin&size=1" | head -c 300` contra o mesmo
pedido com `/uniprotkb/search`.

### `python_repl` só limita o expoente de `**`; o tamanho do resultado fica livre → corrigido a 2026-12-23 (RC53); ver a nota estrutural E09

O avaliador recusa um expoente acima de 1000, mas não o tamanho do que calcula: `(10**1000)**1000`
passa o guarda e calcula um inteiro de 3,3 milhões de bits; mais um `**1000` e são 3,3 mil milhões,
com o GIL preso (o timeout do executor não o pára, D30 e D32). `'x' * 10**9` reserva 1 GB. Medido
em escala pequena: `(10**1000)**100` calcula-se num instante e depois esbarra no limite de 4300
dígitos do `str()`; `'x' * 10**7` também é instantâneo. Os casos grandes não se correram, porque
prenderiam a máquina. A tool está em `dangerous` e pede aprovação, por isso fica para o dono. O
`math_eval` já tem o guarda certo (a estimativa do tamanho do resultado, D32); partilhá-lo aqui
fecha a porta para `**` e `*`.

## 2026-09-30 · revisão dos docs contra o código (Claude, a pedido do dono)

Quatro passagens de agentes compararam cada página dos docs com o código e correram os exemplos
com sondas offline (FakeProvider, `prepare()` dos adaptadores, sockets bloqueados). Os docs passaram
a dizer o que o código faz; os defeitos do próprio código ficam aqui, todos sem tarefa salvo
indicação. Já estavam registados, e não se repetem: o `LLM("grok-…")` depois de um `asyncio.run`,
o batch à tarifa normal, as imagens que o xAI larga, o `thinking_effort` que o OpenAI ignora, o
`@tool(schema=)` com schema completo (C02b) e o `_inline_local_refs` (C02e).

### Núcleo e fornecedores

**Corrigidos, confirmados com sondas a 2026-12-23, todos os desta lista**, salvo o que se segue.
Continuam, de propósito e nos docs: o batch ignora os defaults do `LLM`, e o tecto brando deixa passar
uma chamada quando o gasto está exactamente nele (o `reserve="strict"` não deixa). O `parsed` de um
batch da Anthropic fica vazio, porque quem lê os resultados não tem o schema. O `on_timeout="halt"`
com `on_exhausted="continue"` está na lista de decisões do fim deste ficheiro.

- **`inference_limit` e `RateLimitMiddleware` presos ao primeiro loop.** O `asyncio.Semaphore`
  (`core/_concurrency.py:46`) e o `asyncio.Lock` (`core/_rate_limit.py:36`) nascem fora do loop:
  um segundo `asyncio.run`/`*_sync` com contenção dentro do mesmo `with` dá `RuntimeError: … bound
  to a different event loop`. Com `requests_per_minute < 1` e sem `burst`, `burst=int(rpm)=0` e o
  `abefore` espera para sempre (`_rate_limit.py:31`).
- **`TracingMiddleware` deixa chaves no pedido.** Põe `_otel_span`/`_otel_start` em
  `request.kwargs` (`core/_telemetry.py:40-44`); com OpenTelemetry instalado, cada chamada avisa
  "Unknown parameter(s) ignored" (`_base.py:352-358`), e uma chamada que falha nunca fecha o span.
- **Batch.** `batch_submit` ignora os defaults do `LLM` (manda `max_tokens` 4096 e nenhuma
  `temperature`: `_openai.py:707`, `_anthropic.py:746`), o middleware e o retry; no batch da
  Anthropic o `parsed` nunca se preenche (`_anthropic.py:767`).
- **Fallbacks em string não herdam o `timeout=`**: `_normalize_fallbacks` só passa `api_key`,
  `base_url` e `provider`.
- **`claude-sonnet-5-5` não está nos perfis nem nos preços**: um `tool_choice` forçado passa no
  `prepare()` e daria 400; numa chamada medida dá `UnpricedModelError`.
- **Gemini, `count_tokens`** (`_gemini.py:454-469`): um prompt de sistema dá `RequestError` (o
  google-genai recusa `system_instruction` na Developer API) e as tools não se contam.
- **`thinking_budget=-1`** é recusado em `_llm.py:199`, embora o adaptador Gemini o aceite e o
  sugira na sua mensagem de erro (`_gemini.py:536-543`).
- **Partes e parâmetros.** Os adaptadores mandam `str(part)` para partes que não conhecem, em vez de
  `RequestError` (`_openai.py:209`, `_anthropic.py:202`). `stop`/`stop_sequences` não se traduzem
  entre fornecedores, e um `response_format` explícito é trocado em silêncio pelo `output_schema`
  (`_openai.py:604-611`). A cache explícita do Gemini (`cached_content`) e do OpenAI
  (`prompt_cache_key`, `prompt_cache_retention`) e o `safety_settings` do Gemini caem em "Unknown
  parameter". O `stop_reason` vem cru de cada fornecedor. O xAI devolve em `Response.model` o id
  pedido, não o que respondeu (`_xai.py:305`).
- **Estimativa do `reserve="strict"`.** `_request_size` (`core/_attempts.py:84-97`) só conta como
  não-texto as partes `dict`; `ImagePart`/`DocumentPart` são dataclasses, por isso a margem de
  4000 tokens do `HeuristicEstimator` nunca se aplica. A reserva também fica curta com o thinking
  da Anthropic (`_attempts.py:128` contra `_anthropic.py:617`).
- **Tecto brando com um a mais.** `limit_denial` (`core/_metering/_admission.py:207-219`) só nega
  quando o gasto passa o tecto: ao chegar exactamente a ele ainda deixa passar uma chamada
  (`max_total_tokens=15` → 2 chamadas, 30 tokens), e o `BudgetReport` marca-o em `>=`
  (`toolkit/budget/_report.py:14-27`).
- **Política de step.** `on_low_confidence="escalate"` (e o fallback por baixa confiança) salta o
  `max_cost` (`core/_step_engine.py:118-131`: custo 1.8 com tecto 1e-6, sem `cost_exceeded`).
  `on_timeout="halt"` não pára o flow com `on_exhausted="continue"`
  (`toolkit/flow/_executor.py:621-624`). A `Policy` aceita qualquer valor em `on_timeout`,
  `on_exhausted` e `on_low_confidence`.
- **`PricingRegistry` sem lock** — por confirmar: um `get()` em paralelo com `reset()`/`load()`
  pode fixar `None` no memo `_cache`; decide-o um teste com threads.
- **Coroutines públicas sem `_sync`**, contra a regra do `AGENTS.md`: `GraphStore` e as vistas,
  `Graph.to_dict`, `execute_step`, `execute_flow`, `Agent.iter`, `LLMModerator.moderate`,
  `OpenAIModerator.moderate`, `MemoryPreset.consolidate`, os métodos de `BruteForceIndex` e
  `VectorIndex`.
- **Docstrings desactualizadas:** `APIError` ("An HTTP error response"), o `todo` do `ServerTool`
  (diz que a config é ignorada; os cinco adaptadores levantam `RequestError`) e
  `toolkit/flow/_executor.py:790` ("enforced precisely").

### Tools

**Corrigidos, confirmados com sondas a 2026-12-23, todos os desta lista**, salvo o que se segue.

- **O validador não vê os elementos das listas**: `list[int]` aceita `["wrong"]`
  (`core/_tools/_validation.py:257` só verifica `isinstance(value, list)`).
- **`@tool` num método**: `ToolGroup(obj.m)` corre o wrapper sem `self` e dá `validation_error`
  "missing a required argument: 'self'", embora o schema omita o `self`.
- **`bind_arguments` corre depois das gates**: uma entrada de `schema=` para um nome que não é
  parâmetro passa a validação e só falha depois de o approval handler ser consultado.
- **`_failed`** (`core/_tools/_executor.py:451-468`) larga o `admitted.audit` (aprovação ou
  `GateModify`) quando a tool levanta ou esgota o prazo.
- **`_bounded` num erro** (`_executor.py:188-198`): a nota conta o texto com o prefixo "Tool error
  [tipo]: ", mas só a mensagem é cortada; com limite 40 o modelo recebe 68 caracteres e a nota diz
  "chars 0-40 of 128".
- **`DangerousToolGate`** manda usar `--allow-dangerous-tools`, uma flag que não existe
  (`core/_tools/_governance.py:131-133`).
- **`run_command`** aceita até 600 s, mas o `timeout_s` fica em 120: o executor desiste e o comando
  continua.
- **Redacção.** O fragmento "token" mascara `input_tokens`/`output_tokens` nos traces; escapam
  `export X=`, `access_token:`, camelCase, `bearer` em minúsculas, `mongodb+srv://` e `rediss://`.
- **Uma tool cujo pricer falha fica de graça** (`_executor.py:338-345`).
- **`max_calls` no caminho síncrono** conta sem lock (`_run_tool_sync` → `_spent`); com threads
  não se reproduziu (30 ensaios × 40 threads).
- **Pistas de instalação pelo PyPI**, onde o pacote não está: `_youtube.py`,
  `_providers/_imports.py:19`, `_tokens.py:49`, `graph/_networkx.py:15`, `resources/_codecs.py:89`,
  `resources/_serializers.py:67`, `agents/_manifest.py:353`, `prompts/_variables.py:84`,
  `prompts/_template_engines.py:65`.

### Agentes e flows

**Corrigidos, confirmados com sondas a 2026-12-23, todos os desta lista**, salvo o que se segue.
O `ai-arch agent validate` recebe o módulo que regista a estratégia (`--import`).

- **Tarefa multimodal em texto.** Fora de `react` e `completion`, as oito estratégias fazem
  `str(task)`: um `ImagePart`/`DocumentPart` entra no prompt como repr Python, com os bytes
  (`_plan_execute.py:143`, `_reflexion.py:146`, `_rewoo.py:163`, `_tot.py:192`, `_lats.py:263`,
  `_self_discovery.py:162`, `_llm_compiler.py:201`, `_generate_review.py:148`). Saídas: recusar
  tarefas que não são texto, ou propagar as partes.
- **ReWOO.** Ignora o `system` (nem a spec nem o parâmetro da factory chegam a uma chamada);
  substitui `#E1` como substring, o que estraga `#E10` (`_rewoo.py:97-102`; o `llm_compiler` já foi
  corrigido); ordena as evidências como strings (`#E10` antes de `#E2`).
- **Iterações a zero.** `Flow(max_iterations=0)` é aceite (`_flow.py:166`), e o `reflexion` aceita
  `max_retries: 0`: zero tentativas, zero chamadas, resposta vazia.
- **LATS.** `best_score` começa em 0.0 com `>` (`_lats.py:179-183`): com todas as notas a 0.0, o
  solver recebe "Best answer: " vazio.
- **Replan.** O `plan_execute` e o `llm_compiler` voltam a chamar o planner com as mesmas entradas,
  sem o feedback da falha; o `llm_compiler` detecta "REPLAN" como substring ("No need to replan"
  dispara um replan).
- **Chamadas sem uso:** o `reflexion` corre o `reflect` depois da última tentativa falhada, e o
  `lats` no último rollout.
- **`ReasoningSpec.from_mapping`** (`_spec.py:50-73`) aceita `timeout: "30"` (falha no build com
  `TypeError`), dá `TypeError` com `knobs: 5`, aceita `max_iterations: 0`, transforma `system: null`
  e `strategy: null` na string "None", e o mapping de `output_schema` ignora chaves desconhecidas. A
  spec não aceita `deepcopy`, `pickle` nem `asdict` (`MappingProxyType`) e não tem `to_dict`.
- **`Flow.as_step()`** põe o `scope` do flow aninhado no step que o envolve (`_flow.py:367`) e a
  execução aninhada aplica-o outra vez: `transform` e `enrich` correm duas vezes.
- **`State.merge(strategy="collect")`** (`_state.py:209-214`) estende a lista no sítio (a mudança
  aparece num snapshot anterior), perde um valor escalar que já lá estava e, com um só escritor,
  substitui em vez de acrescentar.
- **`ai-arch agent validate`** corre noutro processo: um manifesto com estratégia custom dá
  "unknown strategy".
- **`generate_review_flow`/`generate_review_initial_state`** não estão no topo nem em
  `ai_arch_toolkit.toolkit`, ao contrário das outras oito factories. Via `Agent`, o
  `generate_review` corre sempre ReAct interno, porque recebe sempre um `ToolGroup` (talvez
  intencional).

### Memória, grafo, prompts e recursos

**Corrigidos a 2026-12-23, todos os desta lista** (os dois "por confirmar" confirmaram-se). Testes:
`tests/memory/`, `tests/graph/test_store.py` (`TestSharedBackend`, `TestDeepCopy`), `tests/resources/`,
`tests/prompts/`. O grafo deixou de ter índice de tipos próprio: quem responde é o backend.

- **Conteúdo em lista.** `_extract_text` (`toolkit/moderation/_middleware.py:96-106`) e
  `_extract_query` (`toolkit/memory/_middleware.py:90-100`) só lêem strings e dicts com `"text"`:
  com `user(["texto"])`, `user(["x", image(…)])` ou `user([cache(…)])` nada é moderado, e o
  `MemoryMiddleware` não injecta memórias. O teste `tests/moderation/test_middleware.py:142-146` só
  cobre dicts.
- **`MemoryPreset.consolidate()` apaga o que não é duplicado**: os nós sem valores escalares
  colidem na chave `""`, também entre tipos (`toolkit/memory/_presets.py`); cinco nós diferentes
  deram três removidos.
- **Grafo.** O índice de tipos fica velho depois de `get_subgraph()` + `add`, ou com um backend
  partilhado (`_facade.py:112-129`); `Graph.copy()` diz "deep copy" mas partilha metadados e
  conteúdo (`_store.py:210-221`); `NetworkXBackend.find_all_paths` repete o caminho por cada aresta
  paralela.
- **Serializers.** `TextSerializer` e `MarkdownSerializer` passam folhas não escalares ao
  `json.dumps` (`_serializers.py:84-93`): uma `date` de TOML ou YAML dá `TypeError` nu em vez de
  `ResourceSerializationError`.
- **`load_resources(extensions={"md"})`**, sem o ponto, não carrega nada e não avisa
  (`_resolver.py:152`), enquanto `register_codec(extensions=("md",))` aceita sem ponto.
- **Fingerprint com caminhos absolutos.** `PromptTemplate.fingerprint` inclui o
  `metadata["manifest"]` e a proveniência das secções (`_manifest.py:260-265`,
  `_templates.py:153-166`, `:361-368`): depende da máquina e, num manifesto `package://` em zip,
  muda a cada carga e aponta para um directório temporário já apagado.
- **`_infer_manifest_variables`** (`_manifest.py:685`) salta as secções `template:` com `select`:
  as variáveis do excerto nunca se inferem e o render falha sempre, a menos que estejam em
  `variables:`.
- **Por confirmar:** um selector com `${var}` grava o valor resolvido na proveniência
  (`_sources.py:123-135`), contra a regra "nomes, não valores"; no layout de texto, uma secção que
  só tem subsecções duplica o separador (`_layouts.py:176-189`).

### Exemplos

**Corrigidos a 2026-12-23.**

29 dos 47 exemplos não têm `from __future__ import annotations`; o `24` lista o `csv_read` como
seguro e escreve "All tools available" com 19 nomes; a docstring do `32` promete passos com `when`
que o código não usa; a do `36` fala de chaves da Anthropic e do xAI que o script não usa.

## 2026-10-02 · Frente O (Claude): achados fechados

- "OpenAI: `thinking_effort` sem `thinking=True` perde-se em silêncio" → resolvido pela D45: o
  esforço aplica-se sozinho no host oficial.
- "Os resultados de batch são preçados à tarifa normal" → resolvido: `_estimate_response_cost` e o
  `BaseProvider._answer` recebem `batch`, e os caminhos de batch do OpenAI (Responses e Chat
  Completions), dos servidores compatíveis e da Anthropic preçam à tarifa de batch. Testes que
  falharam antes com o dobro do custo.
- Encontrados e corrigidos na O04, sem entrada anterior:
  - a tabela de regras do OpenAI supunha que um modelo da geração actual não raciocina sem
    esforço enviado; o gpt-5, os 5.5, os 5.6, o o3 e os GPT-6 raciocinam e recusavam a
    `temperature` que o `LLM` manda sempre (400). Os esforços e o esforço por omissão de cada
    modelo passaram a vir de medições ao vivo;
  - o teste ao vivo do 4xx usava `max_tokens=10_000_000`, que a Responses aceita; passou a
    `top_logprobs=50`.
- `research/agent-strategies/02-react.md` (linhas 13 e 144) e `00-index.md` (linha 65) diziam que
  o OpenAI não reenvia o raciocínio → corrigidos com autorização do dono (2026-10-02), que levantou
  para isto a regra da R00 sobre `research/`.

## 2026-10-04 · Frente A (Claude): visto na A03

- **`~utilizador` que não existe faz `read_file`, `list_directory` e `search_files` levantar.**
  O `Path(path).expanduser()` de cada uma fica fora do `try`, e um `~nome` de um utilizador que o
  sistema não tem levanta `RuntimeError` ("Could not determine home directory"), contra a regra das
  tools do toolkit de devolver uma frase de erro. O executor apanha-o, mas a pessoa recebe "Tool
  execution failed". Reprodução: `read_file("~nao_existe/x")`. O `cwd` novo do `run_command`
  (A03) já devolve "Not a directory".
- **Um nome, uma tool, só no `ToolGroup`** (da revisão independente da A03). O `prepare_tools`
  manda nomes repetidos para `tools=[a, b]` ou `tools=[grupo1, grupo2]`, que os fornecedores
  recusam com um 400, e o `execute_tool`/`run_tools` com uma lista corre em silêncio a primeira
  que encontrar. Os fluxos dos agentes recebem um `ToolGroup` e estão protegidos.

## 2026-10-08 · Frente T (T06 a T09) e vaga 1 da frente C (C02, C06, C08): visto pelo caminho

Resolvidos nesta vaga, de entradas anteriores:

- "Um nome, uma tool, só no `ToolGroup`" (2026-10-04) → resolvido pela C02 (D62): dois nomes
  iguais numa lista ou entre grupos levantam `ValueError` no `prepare_tools`, no `execute_tool` e
  no `run_tools`, antes de qualquer envio.

Por decidir ou por confirmar, sem tarefa:

- **Brave, quota mensal.** O 429 da quota do mês (`QUOTA_LIMITED`) sai como `rate_limited`
  repetível, como o do segundo; a Brave não documenta os valores de `code`. Depois de um 429 sem
  `Retry-After`, o host descansa 1 s (`cooldown_s`), o que não chega para a quota. Precisa de uma
  verificação ao vivo do corpo e, talvez, de um leitor que distinga os dois.
- **GBIF, o `match` v1 está obsoleto.** O `gbif_species_match` usa `/v1/species/match`, que o GBIF
  marca como obsoleto a favor do serviço de matching v2. Pede uma ficha própria.
- **WHO GHO, a API OData foi anunciada como obsoleta** perto do fim de 2025, e não documenta
  `$count` (as listas pedem uma linha a mais para saber se há mais). Os comandos ao vivo da T08
  verificam se ainda responde.
- **USGS, `min_magnitude=0.0` por omissão** deixa de fora os sismos de magnitude negativa; e cada
  página do `earthquake_search` pede o `count` de novo.
- **World Bank, a pesquisa de indicadores** varre 10 a 30 páginas do catálogo por chamada; uma
  cache pedia expiração e um reset nos testes, fora do âmbito.
- **Fontes cujos corpos de erro vêm do código-fonte ou de gravações, não da documentação:** RCSB
  PDB e ChEMBL (T07b), Europe PMC `errMsg` e o cabeçalho `message` da NVD (T06; as páginas da
  Europe PMC, NCBI, NVD e Semantic Scholar não se leram daqui). Os comandos ao vivo das fichas
  confirmam-nos.
- **C06, o catálogo:**
  - a tabela de perfis da Anthropic não diz que modelos adaptativos pensam sem pedir, por isso o
    `thinking_mode` deles fica `None`;
  - o `claude-sonnet-5-5` e o `claude-haiku-5-5` não têm preço na tabela;
  - vários modelos da semente acabam entre Outubro e Dezembro de 2026 (gpt-image-1 a 23/10,
    Sonnet 4.5 a 30/11, e outros a 1/12);
  - a documentação do xAI contradiz-se sobre function calling no modelo multi-agente;
  - a Meta documenta 1 a 10 imagens de entrada numa edição; o adaptador aceita uma.
- **C02:** o `const` de um schema não é verificado (decisão do dono, se o quiser); o Gemini pode
  recusar `x-request-id` como nome de parâmetro (a C02f, ao vivo, di-lo).
- **`python_repl` e o `re`:** o mesmo congelamento do `regex_search` (D66) acontece numa regex que
  recua dentro do código que o `python_repl` avalia; o sandbox corre no processo.
- **O custo de ler um ficheiro enorme às janelas:** cada janela do `read_file` descodifica desde o
  início até ao `offset`, por isso ler um ficheiro de centenas de MB inteiro custa O(N²). Fica
  documentado na docstring; um salto por bytes em UTF-8 puro resolvia-o.

## 2026-10-11 · revisão completa do código (Claude, a pedido do dono)

Três agentes leram por inteiro cada ficheiro de `src/ai_arch_toolkit` (fora o `nanope`) — núcleo e
fornecedores; executor de tools, agentes, flow, budget, memória, prompts, recursos e CLI; as tools
do toolkit — e o coordenador reviu a estrutura, o empacotamento, os testes, o CI, os docs, os
exemplos e os scripts. Cada achado foi provado com uma sonda offline (FakeProvider, servidor de
loopback, `_http._open` simulado, sem rede nem `live_api`); os altos e os médios o coordenador
reproduziu-os de novo. As sondas estão em `blackboard/prototypes/2026-10-review/`, com um README
que diz que achado cada uma prova. Estado à data: 8 425 testes passam (59 saltados, todos do `nanope`), ruff e
pyright limpos, cada módulo real com 86 % ou mais de cobertura. Todos sem tarefa; os IDs `RC` são
para os discutirmos um a um. A gravidade é a do revisor: alto, médio, baixo.

Resolvidos, de entradas anteriores: o `step_end` em falta quando `max_wall_s` é excedido e a flag
`--allow-dangerous-tools` que o `DangerousToolGate` mandava usar. Os outros achados que os revisores
encontraram já registados continuam presentes e não se repetem aqui; estão na secção
"Achados anteriores confirmados", no fim.

### Agentes e flows

- **RC01 [alto] → corrigido a 2026-12-22 · Dois agentes em `Flow(a.as_step(), b.as_step())`: o segundo não faz nada.** As
  estratégias guardam as flags do ciclo (`needs_llm_call`, `has_tool_calls`, `turn`;
  `search_done` na ToT e na LATS) no estado operacional partilhado, e o `as_step()` devolve ao flow
  de fora cada chave que mudou sem nunca correr o `init_state` do agente
  (`toolkit/agents/flows/_react.py:58,89-98,183-187`, `toolkit/flow/_flow.py:346-381`). Reprodução:
  dois `Agent(ReasoningSpec(strategy="react"))` sobre `fake_llm`, em
  `Flow(replace(a.as_step(), name="researcher"), replace(b.as_step(), name="writer"))` → o
  primeiro faz 1 chamada, o segundo 0, `answer == "research notes"` e o step do segundo dá
  sucesso. O mesmo com ToT seguida de LATS, e com qualquer agente que corra duas vezes num flow
  cíclico. Sem o `replace`, dois agentes da mesma estratégia nem se compõem: o step tem o nome do
  flow (`ValueError: Duplicate step name: 'react'`) e o `as_step()` não aceita `name=`. Direcção:
  um `as_step(name=...)` que construa um estado novo com `_make_state` e devolva só
  `answer`/`response`, ou flags com espaço de nomes por run.
- **RC02 [médio] → corrigido a 2026-12-23 · LLM Compiler deixa subtarefas a correr depois de o run acabar.**
  `asyncio.gather(*[_run_one(t) ...])` sem `TaskGroup` nem `return_exceptions`
  (`toolkit/agents/flows/_llm_compiler.py:166`): quando uma subtarefa levanta `AdmissionDenied`, as
  irmãs ficam soltas. Reprodução: `BudgetPolicy(max_llm_calls=2)` e um plano de 2 tarefas → o
  `flow.run()` devolve `budget_exceeded` com uma chamada do executor ainda em curso (`live == 1`),
  que acaba depois de o meter fechar; as tools seguintes dessa subtarefa correriam depois de o
  chamador achar que o run acabou. O `execute_tools` do ReAct já se protege disto.
  **Resolução:** o compilador espera por todas as tarefas antes de propagar o erro.
- **RC03 [médio-baixo] → corrigido a 2026-12-23 · O resultado de um flow DAG aninhado depende de qual irmão acaba por
  último.** O `as_step` reporta `final_result`, o último step não saltado por ordem de conclusão
  (`toolkit/flow/_flow.py:82-88,361-376`). Reprodução: DAG interno `[fetch (falha), other (ok),
  use (after fetch)]` → se o `fetch` falhar primeiro, o flow de fora continua sem erro; se falhar
  por último, pára com `'fetch failed'`. Pede uma regra explícita (qualquer falha não tratada, ou
  os steps terminais declarados).
  **Resolução:** o resultado de um DAG é o do último step declarado, não o do que acabou por último
  (`FlowResult.final_step`, `failed_step`).
- **RC04 [médio-baixo] → corrigido a 2026-12-23 · O ReAct corre tools no último turno, e ninguém lê o resultado.** Quando o
  modelo ignora o aviso de turno final, o `execute_tools` corre na última passagem
  (`toolkit/agents/flows/_react.py:59,75,189-195`). Reprodução: `max_iterations=2` com um modelo
  que chama sempre `send_email` → 2 chamadas ao LLM, 2 envios, `answer == ''`. O segundo envio é um
  efeito que nenhum modelo vê.
  **Resolução:** as tools pedidas no último turno não correm.
- **RC05 [baixo] → corrigido a 2026-12-23 · `parse_score` lê respostas comuns como 1.0** (`toolkit/agents/flows/_common.py:50-57`):
  `"Score: 0.7/1.0"`, `"0.4 on a scale from 0 to 1"` e `"0.3 (1 = best)"` dão 1.0, acima do limiar
  0.9, e a ToT e a LATS param com uma resposta medíocre; `"-0.5"` dá 0.5.
  **Resolução:** a escala não conta como nota: "0.7/1.0" vale 0,7.
- **RC06 [baixo] → corrigido a 2026-12-23 · A LATS altera a árvore do estado no sítio** (`toolkit/agents/flows/_lats.py:130,168-176`):
  o `mcts_root` recebe o filho novo e a retropropagação antes das chamadas de reflexão e solução;
  se estas falharem sob `Policy(retry=...)`, a nova tentativa junta outro filho e retropropaga de
  novo pela mesma simulação.
  **Resolução:** a `lats` trabalha numa cópia da árvore.
- **RC07 [baixo, por confirmar] → corrigido a 2026-12-23 · Os callables `when` e `Scope` correm fora do meter.** Um scope
  próprio só se liga dentro de `_execute` (`toolkit/flow/_executor.py:655-674`), por isso uma
  chamada ao LLM feita num `Scope.transform` (um resumidor, por exemplo) não é medida nem limitada.
  **Resolução:** o `Scope` e o `when` correm sob o meter do run, e uma recusa do orçamento passa.
- **RC08 [baixo] → corrigido a 2026-12-23 · Manifestos de agente: `null` nem sempre quer dizer "não definido".**
  `model.temperature`, `strategy.knobs`, `strategy.llm_kwargs` e `metadata` não estão em `Maybe`
  (`toolkit/agents/_manifest_shape.py:55,68-69,113`): `temperature: null` e `knobs: null` são
  recusados, `max_tokens: null` é aceite. O JSON Schema publicado tem a mesma falha; o
  `docs/agents.md` diz que `null` é "não definido".
  **Resolução:** `null` é "não definido" em todos os campos.
- **RC09 [baixo] → corrigido a 2026-12-23 · Um `system_file` com `://` escapa ao `allowed_roots` e à impressão digital.** Os
  valores com `://` saltam a verificação de raízes e o hash, mas `_read_phase_prompt` lê-os como
  caminhos locais (`toolkit/agents/_manifest.py:513-521,557-566,146-149`). Reprodução (precisa de
  uma pasta chamada `x:`): `system_file: "<fora>/x://secret.txt"` carrega, `planner_system` fica
  com o segredo e `referenced_fingerprints == {}`.
  **Resolução:** um `system_file` com `://` é um caminho local, verificado como os outros.

### Núcleo, metering, budget e fornecedores

- **RC10 [alto] → corrigido a 2026-12-22 · O pior caso reserva os tokens de saída errados.** `_max_output_tokens`
  (`core/_attempts.py:162-168`) lê `request.kwargs["max_tokens"]`, não o que o adaptador manda.
  Reprodução: `LLM("gpt-5.5").complete(..., max_completion_tokens=100_000)` manda
  `max_output_tokens=100000` (`_responses.py:493`; o compatível igual, `_openai_compatible.py:581`)
  e reserva 4096; o `grok-4.20-multi-agent` tira o `max_tokens` (`_xai.py:630`) e vai sem tecto
  com 4096 reservados; a Anthropic 4.5 com `thinking=True` manda 14096 contra 4096 (esta parte já
  estava em "Estimativa do `reserve="strict"`", 2026-09-30). Ficam curtos o `reserve="strict"`, o
  limite de falhas (D49) e a reserva partilhada (D57): runs paralelos podem passar o `max_cost` de
  um `SharedMeter`. Direcção: um gancho puro do adaptador, `output_token_bound(prepared)`, como o
  `image_token_bound`; o multi-agent, sem limite, recusado sob strict/partilhado.
- **RC11 [médio] → resolvido pela D67 · Uma chamada bem-sucedida sem usage fica com custo ilimitado.**
  `_settlement_cost` (`core/_attempts.py:197-198`) liquida-a como `Cost.unknown(...)` sem
  `at_most`; a D49 só deixa ilimitados as tools do fornecedor e os pricers que falham. Reprodução:
  um modelo local a `ModelPricing()` ($0) cujo servidor não manda usage no stream →
  `unknown_cost_count=1`, e a chamada seguinte sob `BudgetPolicy(max_cost=5)` dá
  `BudgetExceeded("a prior call could not be priced")`; um 500 no mesmo modelo fica limitado e não
  bloqueia. Também nos prompts bloqueados do Gemini sem `usage_metadata` (RC25). Direcção: o mesmo
  limite do pior caso que as falhas já têm.
- **RC12 [médio] → corrigido a 2026-12-23 · Um `*_sync` dentro de um loop a correr usa o client do primeiro loop.** O
  `_run_sync` corre a chamada num segundo loop vivo (`core/_sync.py:141-175`), e o
  `LoopAwareClientCache` só reconstrói o client quando o loop antigo fecha
  (`core/_providers/_base.py:156-176`), cuja docstring diz que dois loops vivos não são suportados.
  Reprodução (servidor de loopback): `await llm.complete()` e depois `llm.complete_sync()` no mesmo
  loop → o servidor recebe o pedido e a chamada levanta `ResponseError: ... RuntimeError('<Event>
  is bound to a different event loop')`; indeterminada, talvez cobrada, sem retry. É o caso que o
  `_run_sync` anuncia (Jupyter, FastAPI). Direcção: um client por loop vivo.
  **Resolução:** um client do SDK por loop vivo. Estrutural: ver E06.
- **RC13 [médio] → corrigido a 2026-12-23 · Documentos dados por URL ou `data:` URL vão mal codificados.** Anthropic
  (`_anthropic.py:203-212`): `document("https://…/doc.pdf")` vai como
  `{"type": "base64", "data": "https://…"}`, e um `data:` URL leva o prefixo dentro de `data` (o SDK
  tem `URLPDFSourceParam`). Compatível (`_openai_compatible.py:141-143`):
  `file_data: "data:application/pdf;base64,https://…"`, e o prefixo duplicado num `data:` URL.
  Gemini (`_gemini.py:229-235`): o URL é descodificado de base64 para 18 bytes de lixo mandados
  como PDF, sem erro; um base64 inválido levanta `binascii.Error` cru. Por confirmar: no Responses
  (`_responses.py:210-214`) um `data:` URL vai em `file_url` e o OpenAI espera-o em `file_data`; na
  Anthropic uma imagem em `data:` URL vai como fonte `url`. A normalização das fontes está copiada
  em 7 sítios (`_content`, `_base.image_bytes`, `_responses._media_url`, o `_part` do compatível,
  o `_block` da Anthropic, o `_part` do Gemini, o `_image_url` do xAI).
  **Resolução:** um leitor único dos bytes, do tipo e do endereço (`core/_parts.py`). Estrutural:
  ver E05.
- **RC14 [médio] → corrigido a 2026-12-23 · A cadeia de fallbacks pára no primeiro candidato que recusa no `prepare`**
  (`core/_attempts.py:464-483`, `can_recover` em `:525-530`). Reprodução: o primário dá 503, o
  fallback b recusa (`thinking_effort="max"`, que não aceita), o c nunca é tentado e o chamador
  recebe o `RequestError` de b em vez do 503. O `docs/llm.md:162` diz que um `RequestError` é
  terminal porque repetir o mesmo pedido não adianta, o que não vale para outro modelo.
  **Resolução:** a cadeia continua, e o erro que sai é o primeiro, com uma nota por cada candidato
  que recusou. Um modelo sem preço debaixo de um orçamento continua a parar a chamada, de propósito.
- **RC15 [médio] → corrigido a 2026-12-23 · Middleware que reconstrói o `Request` à mão perde a geração de imagem.**
  `TracingMiddleware.before` (`core/_telemetry.py:39-45`) e `MemoryMiddleware.abefore`
  (`toolkit/memory/_middleware.py:69-75`) constroem `Request(...)` campo a campo sem `image=`, e o
  `_attempts.prepare` encaminha para `prepare()` em vez de `prepare_image()`. Reprodução:
  `generate_image()` com qualquer dos dois → o fornecedor recebe `image=None` (com `_otel_*` nos
  kwargs, ou `system="Relevant memories: …"`); um modelo de imagem do OpenAI responde "is an image
  model: call generate_image()". Direcção: `dataclasses.replace(request, …)`; o middleware de
  memória salta pedidos de imagem.
  **Resolução:** o que um hook deixa de fora é reposto. Estrutural: ver E07.
- **RC16 [médio] → corrigido a 2026-12-23 · `StreamResponse` é O(n²) e bloqueia o loop.** Em cada chunk junta todos os
  anteriores e corre `json.loads` (`core/_response.py:290-301`), mesmo num stream de texto.
  Medido: 40 000 chunks (200 KB de prosa) → 4,5 s; um stream JSON de 40 000 chunks → 33,6 s de CPU
  no loop. Direcção: um buffer corrente e o parse só no `partial_parsed`, ou só quando se pediu
  JSON.
  **Resolução:** o texto junta-se uma vez, e o JSON só se lê quando alguém pede o `partial_parsed`.
- **RC17 [médio-baixo] → corrigido a 2026-12-23 · Um `ProviderTimeout` dentro de um step passa por timeout do step.** O
  `ProviderTimeout` é um `TimeoutError`, e o `except TimeoutError: return None` de `_attempt`
  (`core/_step_engine.py:147-152`, também `:267-268`) apanha-o. Reprodução:
  `Policy(retry=RetryConfig(max_retries=2))` e um step que levanta `ProviderTimeout` →
  `attempts=1`, decisões `('timeout',)`, `error="Step timed out"`, aplica-se o `on_timeout`; um 503
  no mesmo sítio é repetido (`attempts=2`). Atinge as estratégias que não apanham erros do LLM:
  plan_execute, rewoo, o reflect da reflexion, self_discovery, tot, lats, llm_compiler e
  generate_review sem tools. Direcção: `asyncio.timeout(...)` e `cm.expired()`.
  **Resolução:** só o prazo da própria política é um timeout do step; o do fornecedor repete-se como
  qualquer erro.
- **RC18 [médio-baixo] → corrigido a 2026-12-23 · Budget strict ignora o `RunConfig.pricer`.** `BudgetController(policy)`
  usa por omissão um `HeuristicEstimator()` que preça pela tabela global
  (`toolkit/budget/_controller.py:27,36`, `_estimator.py:36-39`); só o `budget_scope` liga o
  pricer. Reprodução: `RunConfig(controller=BudgetController(BudgetPolicy(max_cost=1,
  reserve="strict")), pricer=AppPricer())` para um modelo que só o `AppPricer` preça → "cannot
  price this operation under a strict budget" e 0 chamadas; para um modelo nas duas tabelas, a
  reserva usa os preços errados.
  **Resolução:** o `MeterScope` dá o pricer do run ao estimador por omissão
  (`BudgetController.priced_by`).
- **RC19 [médio-baixo] → corrigido a 2026-12-23 · Gemini: o `max_output_tokens` explícito é trocado pelo `max_tokens` do
  `LLM`** (`_gemini.py:644-646`): pedir 20000 manda 4096. Nos adaptadores OpenAI o nome nativo
  ganha.
  **Resolução:** o nome da API ganha ao valor por omissão do `LLM`.
- **RC20 [médio-baixo] → corrigido a 2026-12-23 · A anotação de `tools=` do `LLM` não aceita `ServerTool`.**
  `complete`/`complete_sync` anotam `list[dict[str, Any]] | ToolGroup | Callable[..., Any] | None`
  (`core/_llm.py:274`, `:560`), mas o uso documentado é `tools=[web_search()]`:
  `uv run pyright examples` dá erro em `examples/25_server_tools.py:20` e
  `examples/48_generate_image.py:41`. Em execução funciona.
  **Resolução:** `tools: Tools` em todos os métodos.
- **RC21 [baixo] → corrigido a 2026-12-23 · `parse_tool_args` devolve JSON que não é objecto tal como vem**
  (`core/_providers/_base.py:751-761`): `"null"`, `"[1,2]"` ou `"5"` passam, e o
  `Response.to_message()` (`core/_response.py:228-231`) levanta `TypeError`/`ValueError` a meio de
  um ciclo de tools. Um servidor compatível que mande `"null"` é plausível.
  **Resolução:** o que não é um objecto fica em `{"_raw": …}`, e `null` vale `{}`.
- **RC22 [baixo] → corrigido a 2026-12-23 · Um stream largado sem ser iterado guarda a reserva até o scope fechar**
  (`core/_attempts.py:512`, sem finalizador). Reprodução: `max_llm_calls=1`, um `llm.stream()`
  largado → o `complete()` seguinte dá `BudgetExceeded` com 0 chamadas. O `docs/llm.md:246` diz que
  esse stream "releases its reservation".
  **Resolução:** um stream largado liberta a reserva quando o objecto desaparece, também num tecto
  partilhado.
- **RC23 [baixo] → corrigido a 2026-12-23 · O `prepare()` deixa sair excepções cruas em vez de `RequestError`:** uma
  mensagem de sistema com imagem dá `TypeError` (`_base.py:669-678`), base64 inválido no Gemini dá
  `binascii.Error` (`_gemini.py:232`), um `data:` sem vírgula dá `IndexError` (`_base.py:727`).
  Escapam ao tratamento de `RequestError` e à família dos fallbacks.
  **Resolução:** qualquer erro do `prepare()` vira `RequestError`.
- **RC24 [baixo] → corrigido a 2026-12-23 · `close()` fecha o client do SDK e deixa-o em cache** (`_base.py:184-197`):
  depois de `await llm.close()`, a chamada seguinte dá `RequestError(... client has been closed)`
  em vez de o reconstruir.
  **Resolução:** `close()` esquece os clients, e a chamada seguinte cria outro.
- **RC25 [baixo] → corrigido a 2026-12-23 · Gemini: um prompt bloqueado (sem candidatos) vira um `Response` vazio** com
  `stop_reason=""` (`_gemini.py:419-420`), e perde-se o `prompt_feedback.block_reason`; com a RC11,
  fica também com custo ilimitado.
  **Resolução:** o motivo do bloqueio vem em `stop_reason`; sem candidatos e sem motivo é
  `ResponseError`.
- **RC26 [baixo] → corrigido a 2026-12-23 · Gemini repete o `_raw` sem verificar que ainda corresponde à mensagem.** O
  `_model_turn` não tem a verificação que a Anthropic e o Responses fazem: um histórico editado é
  reenviado como estava.
  **Resolução:** o turno guardado só se repete se ainda disser o mesmo que a mensagem.
- **RC27 [baixo] → corrigido a 2026-12-23 · O pedido prepara-se uma vez antes do middleware** (`core/_attempts.py:510`): um
  pedido que só o middleware tornaria válido é recusado, e com middleware cada chamada prepara
  duas vezes.
  **Resolução:** com middleware, o pedido prepara-se só depois dos hooks. Estrutural: ver E07.
- **RC28 [baixo] → corrigido a 2026-12-23 · Preços que falham em silêncio para baixo:** tokens em cache num modelo sem
  tarifa `cache_read` custam $0 (`core/_pricing.py:343-346`; 7 modelos hoje, o `gpt-5-pro` entre
  eles), e o leitor do TOML de preços ignora chaves desconhecidas (`_pricing.py:127-137`), por isso
  uma tarifa com gralha vale $0.
  **Resolução:** tokens de cache sem tarifa custam o preço da entrada, e uma chave desconhecida no
  TOML é recusada sem carregar nada do ficheiro.
- **RC29 [baixo, por confirmar] → corrigido a 2026-12-23 · Anthropic: `thinking=True` com `tool_choice` forçado não é
  recusado antes de enviar** (`_anthropic.py:717-740`); a documentação do thinking diz que dá 400.
  **Resolução:** confirmado na documentação da Anthropic, e recusado antes de sair.
- **RC30 [baixo] → corrigido a 2026-12-23 · `MeterOperation.abandoned` nunca é lido** (`core/_metering/_operation.py:76-86`):
  a docstring diz que um finalizador o lê; a guarda real é `_PhysicalAttempt.phase`.
  **Resolução:** a marca saiu: quem guarda o fim do stream é o `_PhysicalAttempt.phase`.

### Executor e definição de tools

- **RC31 [médio] → corrigido a 2026-12-23 · Parâmetros Pydantic, dataclass ou Enum nunca são convertidos.** O schema
  anuncia-os (`core/_tools/_schema.py:113-155`) e o `docs/tools.md:19` documenta os Pydantic, mas o
  executor passa à função o JSON cru (`core/_tools/_executor.py:233-240,412-419`). Reprodução:
  `def ship(to: Address)` (Pydantic) → `runtime_error: 'dict' object has no attribute 'city'`;
  `def paint(color: Color, at: Point)` → `'str' object has no attribute 'name'`. Direcção: depois
  da validação, converter cada argumento pela anotação, e uma conversão falhada é
  `validation_error`.
  **Resolução:** Os argumentos são convertidos para os tipos anotados logo antes de a tool correr; a
  conversão é experimentada antes dos gates.
- **RC32 [médio] → corrigido a 2026-12-23 · Uma tool que devolve um valor não serializável rebenta o executor depois do
  efeito.** O `_bounded()` chama `to_model_text()` → `json.dumps(value)` fora do `try`, depois de a
  operação estar liquidada como sucesso (`core/_tools/_result.py:135-139`, via
  `_executor.py:546,577`; `toolkit/_runner.py:96,140`). Reprodução: uma tool que devolve um
  `datetime` ou um `set` → `ToolGroup.execute` e `run_tools_sync` levantam `TypeError`, contra a
  docstring do `run_tools` ("A tool that raises is returned as an error result (never
  propagated)"); dentro do ReAct o modelo recebe um `runtime_error` enganador.
  **Resolução:** qualquer valor vira texto: data, conjunto, modelo Pydantic, bytes (só o tamanho), e
  um ciclo pelo seu `repr`.
- **RC33 [baixo] → corrigido a 2026-12-23 · A conta tardia de uma tool paga não é cobrada.** No timeout, a operação liquida
  "unbilled" (custo 0) e a thread daemon ainda acrescenta à lista de cobrança mais tarde
  (`core/_tools/_executor.py:499-518`, `_billing.py`). Reprodução: uma tool com preço de
  `brave_search` que acaba depois do `timeout_s` → custo medido 0.0 e incerto 0.0. Direcção:
  falhar como indeterminada, limitada pela reserva de uma unidade.
  **Resolução:** uma tool paga que passa do prazo deixa uma unidade como custo incerto.
- **RC34 [baixo] → corrigido a 2026-12-23 · `run_tools`/`execute_tool` não vêem dentro de um grupo numa lista**
  (`core/_tools/_executor.py:55-86`; docstring de `core/_tools/__init__.py:125-130`;
  `toolkit/_runner.py:39-52`). O `prepare_tools([grupo, web_search()])` manda as tools do grupo
  (o padrão dos docs), mas `run_tools_sync(resp, [grupo, web_search()])` dá
  `KeyError: Unknown tool: 'ping'` e o `execute_tool` devolve `unknown_tool`.
  **Resolução:** Uma tool dentro de um grupo numa lista corre pelo próprio grupo, com os gates e o
  `max_calls` dele.
- **RC35 [baixo] → corrigido a 2026-12-23 · `Literal` com valores que não são strings dá um schema contraditório**
  (`core/_tools/_schema.py:167-177`): `Literal[0.5, 1.5]` → `{"type": "string", "enum": [0.5,
  1.5]}`; um modelo que obedeça ao `type` e mande `"0.5"` recebe erro de validação.
  **Resolução:** O schema de um `Literal` ou `Enum` segue o tipo dos valores.
- **RC36 [baixo] → corrigido a 2026-12-23 · `OpenAIModerator` deixa sair excepções do SDK.** Só mapeia `RateLimitError` e
  `APIStatusError` (`toolkit/moderation/_openai.py:48-53`); `APIConnectionError` e
  `APITimeoutError` atravessam o middleware cruas, contra a D24.
  **Resolução:** `core/_providers/_openai_errors.py` é o único mapa de erros do SDK da OpenAI, usado
  pelos dois adaptadores e pelo moderador.
- **RC37 [baixo, desenho] → por decidir (2026-12-23) · `ToolGroup(max_calls=...)` conta todas as runs de um agente**: nada
  chama `reset()`. Está documentado, mas é uma armadilha num agente de longa vida.
  **Resolução:** É o comportamento documentado (`group.reset()` recomeça a contagem). Está na lista
  de dúvidas.

### Memória, grafo, prompts, recursos e conhecimento

- **RC38 [médio] → corrigido a 2026-12-23 · A pesquisa vectorial filtrada por tipo devolve vazio quando outros tipos
  dominam.** O índice devolve os `k*2` primeiros de qualquer tipo e o filtro vem depois
  (`toolkit/memory/graph/_store.py:163-175`). Reprodução: 20 nós `fact` e 1 `rule` →
  `SimilarityView(store, node_type="rule").find("cat", k=3)` devolve `[]`. Atinge as vistas
  semântica e procedimental do preset `cognitive()`.
  **Resolução:** o índice é consultado até haver `k` nós do tipo pedido. Exemplo: 40 factos e 3
  regras → pedir regras dá as regras.
- **RC39 [médio, segurança de desenho] → corrigido em parte · O `MemoryMiddleware` promove texto do utilizador a
  sistema.** Grava as perguntas do utilizador e injecta-as mais tarde no prompt de **sistema**: um
  caminho de prompt injection persistente. As tools `remember` e `forget_memory` de
  `memory_tools` não têm gate (risco "low").
  **Resolução:** cada memória ocupa uma só linha do `system`, sem quebras, e as tools declaram a
  capacidade `memory` e risco médio nas que escrevem. O texto continua a entrar no `system`: mudar o
  lugar é decisão do utilizador (ver dúvidas).
- **RC40 [baixo] → corrigido a 2026-12-23 · `NetworkXBackend.pagerank` perde massa com arestas paralelas**
  (`core/graph/_networkx.py:308-318`): o `out_degree` conta as paralelas e cada predecessor
  contribui uma vez; as ordens somam 0,508 em vez de 1.
  **Resolução:** cada predecessor conta uma vez por aresta; as ordens somam 1.
- **RC41 [baixo] → corrigido a 2026-12-23 · O selector de cabeçalho Markdown pára num `#` dentro de um bloco de código**
  (`toolkit/resources/_selectors.py:129-159`): `MarkdownHeading("Install")` devolve
  ``'Run:\n\n```bash'``, cortado em `# create venv`. O prompt fica truncado em silêncio.
  **Resolução:** um `#` dentro de um bloco de código (``` ou ~~~) já não é cabeçalho.
- **RC42 [baixo] → corrigido a 2026-12-23 · `package://` importa módulos instalados quaisquer, seja qual for a política.**
  O `importlib.resources.files(pkg)` importa o módulo (`toolkit/resources/_loaders.py:60`,
  `toolkit/prompts/_manifest.py:130`). Reprodução: `load_resource("package://this/x.txt",
  policy=ResourcePolicy(allowed_roots=(...)))` imprime o Zen of Python; o `allowed_roots` nunca se
  aplica a `package://`.
  **Resolução:** o pacote encontra-se sem ser importado, e `ResourcePolicy(allowed_packages=…)` diz
  quais se podem ler. O `allowed_roots` continua a valer só para o disco, para não partir manifestos
  que usam `package://`.
- **RC43 [baixo, por confirmar] → confirmado e corrigido em parte · Templates Jinja sem limites de recursos.** O
  `SandboxedEnvironment` não intercepta operadores (`toolkit/prompts/_template_engines.py:67`):
  `{{ 'x' * 10**9 }}` ou `{{ 9**9**9 }}` num template de manifesto podem esgotar memória ou CPU.
  Confirma-se renderizando um com timeout.
  **Resolução:** `*`, `**`, `%`, `center`, `format` e o texto final têm limites. Um ciclo que não
  escreve nada continua a poder gastar tempo: causa estrutural E09 (corre no próprio processo).
- **RC44 [baixo] → corrigido a 2026-12-23 · `KnowledgeRegistry.from_directory` rebenta com um symlink para fora da pasta**
  (`toolkit/knowledge/_registry.py:238-241`): `relative_to(root)` no caminho resolvido levanta um
  `ValueError` cru.
  **Resolução:** a chave é o nome na pasta, não o do ficheiro para onde o link aponta.
- **RC45 [baixo] → corrigido a 2026-12-23 · `MemoryPreset[...]` devolve uma união de vistas**, e o `.find` só existe na
  `SimilarityView`: `uv run pyright examples` dá erro em `examples/29_memory_middleware.py:118`.
  **Resolução:** novo `MemoryPreset.view(nome, tipo)`; o exemplo 29 usa-o.

### Tools do toolkit

A sandbox do `python_repl`, o `FilesystemPolicy` (symlinks, `..`, caminhos absolutos, padrões
`link/*`, moves para fora da raiz) e a porta HTTP (SSRF, redireccionamentos, TLS, chaves nos URLs,
bombas XML) resistiram às tentativas de fuga.

- **RC46 [alto] → corrigido a 2026-12-22 · Tabelas aninhadas multiplicam o texto sem limite.** Uma tabela dentro de uma
  célula entra no texto da célula de fora, e a célula de fora com `rowspan` repete-o em até 500
  linhas; o `_MAX_TABLE_CELLS` conta células por tabela, não caracteres, e recomeça em cada nível
  (`toolkit/tools/_wiki_html.py:340-346`, `toolkit/tools/_tables.py:55-87`), contra o que dizem
  `_tables.py:5-6` e `_wiki_html.py:105`. O `wiki_read` (seguro, sem aprovação) lê páginas que
  qualquer pessoa cria (uma sandbox de utilizador). Reprodução: `wiki_text(html)` com
  `<table><tr><td rowspan=N>…</td></tr>` + `<tr></tr>`×(N−1) + `</table>` aninhado. Medido:
  1 555 B (3 níveis, rowspan 50) → 12,7 MB de texto (×8 199); 9 KB (2 níveis, rowspan 500) → 25,5
  MB; 1 nível já multiplica ×500. Pela mesma fórmula, não medido: 3 níveis com rowspan 500 e
  células de 100 caracteres dão cerca de 12,5 GB a partir de ~14 KB. Direcção: um orçamento de
  caracteres por página que as tabelas aninhadas também gastam; não repetir texto longo em
  `rowspan`; não estender spans de tabelas aninhadas, como o `_spl` já faz.
- **RC47 [médio-baixo] → corrigido a 2026-12-23 · `Retry-After` sem limite** (`toolkit/tools/_http.py:394-405,239-243,748-753,774-776`):
  `float("inf")`, números enormes e datas muito no futuro são aceites como descanso. Reprodução:
  um 429 com `Retry-After: inf` → o host descansa para sempre e cada chamada seguinte levanta um
  `OverflowError` sem tipo (`math.ceil(inf)`), que o executor dá como `runtime_error`;
  `Retry-After: 1e12` bloqueia a tool enquanto o processo viver. Direcção: recusar valores não
  finitos e limitar (1 hora, por exemplo).
  **Resolução:** `Retry-After` limitado a uma hora; o que não é número é ignorado.
- **RC48 [médio-baixo] → corrigido a 2026-12-23 · `http_get` e `scrape_text` rebentam com URLs com caracteres não ASCII**
  (`toolkit/tools/_http.py:875-899`, `_fetch` em `:355-386`): `http_get("https://pt.wikipedia.org/wiki/São_Paulo")`
  → `UnicodeEncodeError` do `http.client`, como `runtime_error`. Direcção: percent-encoding do
  caminho e da query (IRI para URI), ou um `validation_error`.
  **Resolução:** O endereço vai em ASCII: caminho e query em percent-encoding, o domínio em IDNA.
- **RC49 [médio-baixo] → corrigido a 2026-12-23 · `distance_between` rebenta em pontos antípodas** (`toolkit/tools/_geo.py:181-185`):
  o arredondamento põe `a` ligeiramente acima de 1 e `math.sqrt(1 - a)` dá `ValueError: math
  domain error`. Reprodução: `distance_between(-88.857, 0, 88.857, 180)`; 350 de 6 305 pares
  antípodas numa grelha falham. Direcção: limitar `a` a [0, 1].
  **Resolução:** O valor é limitado a [0, 1].
- **RC50 [médio-baixo] → corrigido a 2026-12-23 · `scrape_text` cola palavras** (`toolkit/tools/_web.py:34-62`): só põe
  quebra de linha na abertura de alguns elementos; nada separa `td`/`th`, as etiquetas de fecho,
  `section`, `article`. `<td>Price</td><td>10</td>` → `Price10`; `<h1>Title</h1>Intro` →
  `TitleIntro`. Há dois conversores de HTML para texto; este podia usar o do `_wiki_html`.
  **Resolução:** Cada elemento de bloco começa e acaba numa linha própria e as células ficam
  separadas por ` | `. Continuam a existir dois conversores de HTML (nota estrutural E11).
- **RC51 [baixo] → corrigido a 2026-12-23 · `find_window` trabalha em proporção ao texto vezes a janela**
  (`toolkit/tools/_window.py:129-133,202-225`): constrói passagens para todas as ocorrências, não
  só as mostradas, e cada fusão copia o tuplo. Medido com `find="e"` e `max_chars=100000`: 4,5 s
  por milhão de caracteres, uns 45 s numa página de 10 MB do `http_get`; a thread abandonada no
  timeout continua a gastar CPU.
  **Resolução:** As passagens são feitas uma a uma e o trabalho pára quando a janela está cheia: 10
  MB em 0,4 s. Comparado com o código antigo em 333 330 casos aleatórios, sem diferenças.
- **RC52 [baixo] → corrigido a 2026-12-23 · `unit_convert` lê `"nm"` como milhas náuticas** (`toolkit/tools/_math.py:207`):
  `unit_convert(500, "nm", "m")` → `926000 m`; para um comprimento de onda lê-se nanómetros, e as
  unidades passam a minúsculas, por isso `"NM"` dá o mesmo.
  **Resolução:** `nm` são nanómetros; milhas náuticas são `nmi`, `NM` ou `nautical_mile` (nota de
  actualização no CHANGELOG).
- **RC53 [baixo] → corrigido a 2026-12-23 · `python_repl`: erros sem tipo e uma docstring que promete `math`.**
  `re.search('(', 'x')` (`re.PatternError`) e `'x'.encode('nope')` (`LookupError`) não estão na
  lista de excepções (`toolkit/tools/_python.py:755-766`), e a docstring que o modelo lê (`:723`)
  diz "regex (re), and math", mas `math.gcd(4, 6)` dá "Unknown name: math" (só existem `gcd` e as
  outras soltas). Novos vectores para o achado de 2026-09-18 sobre o tamanho do resultado:
  `list(map(range, [10**12]))[0]` e `sorted(..., key=range)` passam o `_check_range`;
  `[0] * 10**9`, `factorial` e `comb` não têm guarda.
  **Resolução:** `math` existe, os erros de `re` e de codificação são o resultado do programa, e
  cada operação que cresce recusa antes de criar o valor. O tempo total e a memória total continuam
  sem limite: nota estrutural E09.
- **RC54 [baixo] → corrigido a 2026-12-23 · `math_eval` dá erros enganadores** (`toolkit/tools/_math.py:22,151-162`): o tecto
  de 15 000 bits passa o limite de 4 300 dígitos do `str()` (~14 284 bits), e
  `math_eval("2**14500")` manda usar `sys.set_int_max_str_digits()`, que o modelo não pode chamar;
  um resultado NaN (`inf - inf`) sai como "use only the operators…".
  **Resolução:** O tecto passou para 14 000 bits, e um resultado complexo ou indefinido diz o que é.
- **RC55 [baixo] → corrigido a 2026-12-23 · `_human_size` trunca em cada degrau** (`toolkit/tools/_filesystem.py:327-335`):
  `int(size / 1024)` por unidade faz 1,9 GB aparecer como "1.0 GB" e 1 536 B como "1.0 KB".
  **Resolução:** O tamanho é arredondado uma vez só.
- **RC56 [baixo] → corrigido a 2026-12-23 · `json_extract` devolve a grafia do Python, não a do JSON**
  (`toolkit/tools/_json.py:75-77`): `null`, `true` e `1e-05` voltam como `None`, `True` e `1e-05`,
  apesar do `_values.plain`.
  **Resolução:** Os valores saem como o JSON os escreve.
- **RC57 [baixo] → corrigido a 2026-12-23 · `timezone_convert` aceita horas impossíveis e ambíguas em silêncio**
  (`toolkit/tools/_datetime.py:71-76`): `2026-03-08 02:30` em America/New_York, que não existe, sai
  "02:30 EST"; o `01:30` ambíguo do dia do recuo vira EDT sem aviso.
  **Resolução:** Uma hora que o relógio saltou é recusada, com a hora certa sugerida; uma que se
  repetiu dá as duas respostas.
- **RC58 [baixo] → corrigido a 2026-12-23 · arXiv decide "pesquisa avançada" por substring** (`toolkit/tools/_arxiv.py:296-297`):
  `ANDROID malware` e `FORTRAN compilers` contêm "AND"/"OR" e vão crus como `(…)`, enquanto
  `android malware` vira a frase exacta `all:"…"`. Direcção: operadores como palavras inteiras.
  **Resolução:** Um operador só conta entre dois termos, em palavra inteira.
- **RC59 [baixo] → corrigido a 2026-12-23 · Esperas e leituras sem limite de tempo.** O `_Throttle.wait`
  (`toolkit/tools/_http.py:219-228`) dorme sem limite antes de o prazo do pedido começar: com o
  intervalo de 6,1 s da NVD, a 21.ª chamada paralela espera mais de 120 s, o executor desiste e a
  thread ainda manda o pedido depois. O `_error_body` (`:295-302`) lê até 8 KB fora do prazo. O
  `_youtube` constrói `YouTubeTranscriptApi()` com uma `requests.Session` sem timeout
  (`toolkit/tools/_youtube.py:147,299`).
  **Resolução:** Uma chamada a mais de 90 s da sua vez falha logo, sem ocupar lugar; o corpo de um
  erro é lido dentro do prazo; as chamadas do YouTube têm 30 s cada.
- **RC60 [baixo, segurança de desenho] → por decidir (2026-12-23) · O que as tools perigosas deixam passar.** O filho do
  `run_command` herda todas as variáveis de ambiente, as chaves dos fornecedores incluídas. As
  pré-visualizações de escrita mostram até 8 KB de um ficheiro de uma raiz só de escrita nos
  pedidos de aprovação e nas auditorias de dry run (o modelo não as vê).
  **Resolução:** Nada mudou: tirar as chaves do ambiente do `run_command` parte comandos que as usam
  de propósito, e a pré-visualização é para a pessoa que aprova. Está na lista de dúvidas.
- **RC61 [baixo] → corrigido a 2026-12-23 · `filesystem_tools(policy)` não tem `csv_read` ligado à política**, por isso o
  `PathScopeGate` bloqueia a leitura de CSV a quem usa uma política; o `csv_read`
  (`toolkit/tools/_json.py:148`) tem o mesmo `~utilizador` cru de 2026-10-04.
  **Resolução:** `filesystem_tools(policy)` inclui `csv_read` ligado às raízes de leitura, e o
  `PathScopeGate` conhece-o; `~utilizador` que não existe é um `validation_error` em todas.
- **RC62 [baixo, manutenção] → corrigido em parte a 2026-12-23 · Helpers copiados entre módulos:** `_string` em 32 módulos,
  `_int_or_none` em 8 (com semânticas diferentes), `_parse_date` em 7, `_labelled` em 7, `_dict`
  em 6; cinco formatadores de números ad hoc (`_number` ×3, `_decimal`, `_plain`, `_degrees`)
  apesar do `_values`; dois tuplos `_SHAPE_ERRORS`. O `CANDIDATE_TOOLS.md`, um documento de
  planeamento com conteúdo desactualizado (`format` contra `output_format` no YouTube), vai dentro
  do pacote e do wheel.
  **Resolução:** O `CANDIDATE_TOOLS.md` saiu do pacote para `docs/internal/candidate-tools.md`. Os
  helpers repetidos ficam, na nota estrutural E12.

### Estrutura e empacotamento

- **RC63 [alto] → decidido pelo dono a 2026-12-23: fica no pacote · O `nanope` vai no wheel e está partido.** O hatch empacota
  `src/ai_arch_toolkit` inteiro: `uv build --wheel` leva 77 ficheiros do `nanope`, 3,5 dos 5,75 MB
  descomprimidos (61 %), entre eles `bbeh/_results/*.json` (~330 KB cada), um `bun.lock` da app
  Reflex e relatórios. `import ai_arch_toolkit.nanope.research_center` dá `ModuleNotFoundError:
  ai_arch_toolkit.toolkit.tools._dictionary`; o `bbeh` precisa do `inspect_evals` (extra `bench`);
  os 59 testes saltados da suite são todos do `nanope` (`tests/nanope/pending.py`: oito tools que
  o contrato T05–T09 substituiu). O `nanope` é do dono, que o actualiza (R00, T00); a decisão de o
  tirar do pacote também.
  **Resolução:** O `nanope` continua no pacote, por decisão do dono (2026-12-23), e o que não
  importava foi corrigido a 2026-12-24. O passo novo do CI importa todos os módulos do pacote
  construído, menos o `bbeh` e a app Reflex, que precisam de um extra.
- **RC64 [médio] → corrigido em parte a 2026-12-23 · A superfície pública não exporta o ponto de entrada recomendado.** `Agent` e
  `ReasoningSpec` não estão no topo nem em `ai_arch_toolkit.toolkit` (só em
  `ai_arch_toolkit.toolkit.agents`), nem o `SharedBudget`; o `SharedMeter` só no `core`. O topo
  exporta 218 nomes, com os nove flow factories, o `RunState` e o `deprecated`, e cada nome tem 2
  ou 3 caminhos de import. O `ai_arch_toolkit.Node` é o nó da memória (o `core` chama ao do grafo
  `GraphNode`). O `generate_review_flow` em falta já estava registado (2026-09-30).
  **Resolução:** `Agent`, `ReasoningSpec`, `SharedBudget` e o `generate_review_flow` estão no topo,
  com teste (`tests/test_core_exports.py`). Ficam por decidir o número de nomes no topo e os vários
  caminhos de import.
- **RC65 [desenho] → nota estrutural E01 · O estado das estratégias num só espaço de nomes.** Todas as estratégias
  escrevem as chaves privadas (`turn`, `needs_llm_call`, `search_done`, `passed`, …) no mesmo
  estado operacional; é a causa da RC01 e de uma classe inteira de colisões.
  **Resolução:** Os sintomas (RC01, RD21) têm remendo; o desenho continua.
- **RC66 [desenho] → nota estrutural E13 · O `_FlowRun` tem ~590 linhas e 32 métodos** (`toolkit/flow/_executor.py:215-802`):
  mistura ciclo de vida, escalonamento sequencial e DAG, execução das vagas, o canal de eventos da
  D54 e o registo de traces e cortes. Separável em escalonador (vagas, `_Graph`), registo (traces,
  resultados, eventos) e ciclo de vida (meter, prazo).
  **Resolução:** Nada a corrigir no comportamento.
- **RC67 [desenho] → nota estrutural E14 · A fronteira core/toolkit do Flow.** O `StepTrace` do `core` já leva conceitos
  de DAG (`blocked_by`), contra "o core não sabe de Flows" dos docs. O `toolkit/flow` importa o
  `toolkit/budget` só para o atalho `budget_policy=` e o `BudgetReport` (o `Flow` já aceita um
  `RunConfig` com qualquer controlador).
  **Resolução:** Nada a corrigir no comportamento.
- **RC68 [desenho] → nota estrutural E02 · Repetição entre estratégias:** `task_str = task if isinstance(...) else
  str(task)` ×8, os mesmos `_complete` na ToT, LATS e LLM Compiler, regexes de listas numeradas
  duplicadas, a concatenação do sistema interior feita à mão em vários sítios. O `run_react` é o
  único helper partilhado.
  **Resolução:** Os defeitos que a repetição causava estão corrigidos; a repetição, em parte.
- **RC69 [desenho] → notas estruturais E05 e E07 · Três padrões no núcleo que geram vários achados:** o `Request` reconstruído à
  mão em vez de `dataclasses.replace` (RC15); factos que só o adaptador conhece lidos dos kwargs
  pelo meter (RC10, RC11); a normalização das fontes copiada em 7 sítios (RC13).
  **Resolução:** Os três padrões têm remendo: um só leitor de conteúdo (`core/_parts.py`), limites
  pedidos ao adaptador (`core/_input_bound.py`), e o que um hook deixa de fora é reposto.
- **RC70 [desenho] → nota estrutural E15 · Disposição plana.** O `core` tem 29 módulos ao mesmo nível que misturam o
  pipeline de chamada (`_llm`, `_attempts`, `_middleware`, `_retry`, `_policy`, `_rate_limit`), as
  primitivas de execução (`_step`, `_state`, `_step_engine`, `_trace`) e modelos e preços
  (`_pricing`, `_model_catalog`, `_model_id`, `_tokens`), com dois ciclos partidos por imports
  dentro de funções: `_step ↔ _state` (`_state.py:197,242`) e `_pricing ↔ _metering`
  (`_metering/_scope.py:111`). O `toolkit/tools` tem 12 módulos auxiliares, 35 de rede, 8 locais e
  o `dangerous` na mesma pasta.
  **Resolução:** Nada a corrigir no comportamento.

### Testes, CI, docs, scripts e repositório

- **RC71 [médio] → corrigido a 2026-12-23 · `scripts/run_examples.py` falha sempre.** Corre cada exemplo pelo
  `scripts/_example_trace_runner.py`, cujo `_install_tracing` (`:379`) importa `Client`,
  `AsyncClient`, `BatchClient` e `AsyncBatchClient`, que já não existem (`ImportError`). As 31
  saídas em `scripts/output/` (último toque 2026-05-20) são da numeração antiga dos exemplos: só
  01–05 e 07 batem com os nomes actuais. O `scripts/debug_gemini_math.py` chama
  `_execute_sequential`, `_resolve_and_apply_scope` e `_run_step_with_scope`, que já não existem.
  O `todo.md` fala do `AsyncBatchClient` e dessa numeração.
  **Resolução:** O executor de exemplos usa um middleware, e o `debug_gemini_math.py` os eventos do
  flow. Teste sem rede: `tests/test_example_tracer.py`. O `todo.md` só guarda o que falta: refazer
  `scripts/output/`, que custa dinheiro; os ficheiros antigos ficaram como estavam.
- **RC72 [baixo] → corrigido a 2026-12-23 · Buracos no CI.** Nenhum passo verifica o pacote construído (teria apanhado a
  RC63). O `pytest-timeout` está instalado sem timeout global (46 testes marcam-no à mão): um teste
  async pendurado espera pelo limite de 6 h do GitHub. O pyright não corre nos exemplos
  (`uv run pyright examples` encontra a RC20 e a RC45, e 35 acessos a `Optional`). As actions não
  estão fixadas por SHA e o workflow não tem bloco `permissions:`.
  **Resolução:** O CI constrói o pacote, instala-o sozinho e importa-o (`scripts/check_package.py`);
  as actions estão fixadas por commit, o workflow só lê, os exemplos passam no pyright e um teste
  pendurado falha aos 120 s. O passo novo correu na máquina, ainda não no GitHub.
- **RC73 [baixo] → corrigido em parte a 2026-12-23 · Testes.**
  - A maior parte dos testes do `core` está na raiz de `tests/`, contra "the test tree mirrors the
    package" do `AGENTS.md` (`tests/metering` e `tests/graph` espelham-no).
  - O `MockResponse` e o fixture `mock_post` do `tests/conftest.py` imitam o `requests`, que o
    pacote não usa, e ninguém os chama.
  - O comentário das tools no mesmo ficheiro ainda diz "the tool returns its error string" (as
    tools levantam `ToolFailure` desde a D37).
  - Asserções de tempo real que podem falhar num runner lento: `tests/test_rate_limit.py:53`
    (`< 0.1` s) e `:59`, `tests/test_tools_group.py:848`, `tests/test_sync.py:132`,
    `tests/toolkit/test_shell.py:207`.
  - O `tests/wire_contract.py` depende de internos privados dos SDKs
    (`types._GenerateContentParameters`, `models._GenerateContentParameters_to_mldev`,
    `xai_sdk.image._make_generate_request`).
  - `tests/integration/test_provider_transport.py` usa o `claude-sonnet-4-5`, que acaba a
    2026-11-30 (`DeprecationWarning` na suite).
  **Resolução:** Saíram o `MockResponse` e o `mock_post`; os testes de tempo têm margens largas ou
  um relógio falso. Ficam os testes do `core` na raiz de `tests/` e o `tests/wire_contract.py` preso
  a internos dos SDKs (nota estrutural E16).
- **RC74 [baixo] → corrigido em parte a 2026-12-23 · Docs e metadados.**
  - O `docs/tools.md:65` diz que nenhuma tool pré-feita usa a janela, o que contradiz o
    `docs/tools.md:259` e o código (39 módulos importam `_window`).
  - O `docs/llm.md:246` está errado (RC22).
  - A `description` do `pyproject.toml` ("…OpenAI, Anthropic, xAI, and Gemini") está
    desactualizada, e faltam `readme` e `urls` nos metadados.
  - Nunca houve release (sem tags; o `[Unreleased]` tem ~1 570 linhas).
  - O `tmp/pdfs/` e o `brainstorm/` estão versionados.
  - Estão certos e verificados: os imports dos blocos de código dos docs, os caminhos citados, a
    navegação do mkdocs e as 123 tools anunciadas.
  **Resolução:** Docs, descrição, `readme` e endereços do projecto. O `tmp/pdfs/` e o `brainstorm/`
  continuam versionados: decisão do dono.

### Achados anteriores confirmados, ainda presentes

**Corrigidos, confirmados com sondas a 2026-12-23**, com as mesmas excepções da lista de 2026-09-30.

Os revisores voltaram a confirmar estes, já registados:

- **Núcleo:**
  - `RateLimitMiddleware` com `rpm < 1` pendura, e ele e o `inference_limit` ficam presos ao
    primeiro loop;
  - o `count_tokens` do Gemini manda `system_instruction`;
  - `thinking_budget=-1` é recusado;
  - o `Response.model` do xAI é o id pedido;
  - o batch ignora defaults, middleware e retry, e o `parsed` da Anthropic não se preenche;
  - o tecto brando deixa passar uma chamada a mais;
  - um `response_format` explícito é trocado pelo `output_schema`;
  - `str(part)` para partes desconhecidas;
  - as docstrings do `ServerTool` e do `APIError` estão desactualizadas;
  - os fallbacks em string não herdam o `timeout`;
  - as chaves `_otel_*` ficam nos kwargs.
- **Executor:**
  - o `_failed` larga o `admitted.audit`;
  - o `bind_arguments` corre depois das gates;
  - a nota do `_bounded` conta mal o corte nos erros;
  - o `max_calls` conta sem lock no caminho síncrono.
- **Agentes e flows:**
  - a ReWOO ignora o `system`, substitui `#E1` como substring (parte o `#E10`) e ordena as
    evidências como strings;
  - o `Flow.as_step()` aplica o scope duas vezes;
  - o `best_score` da LATS começa em 0.0 com `>`;
  - o reflect da Reflexion corre depois da última tentativa falhada;
  - o `ReasoningSpec.from_mapping` faz de `null` a string `"None"`;
  - as tarefas multimodais passam por `str(task)`;
  - o `generate_review_flow` não está exportado no topo;
  - faltam os `_sync` do `GraphStore`, das vistas, do `Agent.iter` e outros.
- **Grafo e memória:**
  - o índice de tipos do grafo fica desactualizado;
  - a docstring de `Graph.copy` diz "deep copy";
  - o `find_all_paths` repete caminhos;
  - o `MemoryPreset.consolidate` apaga o que não é duplicado;
  - o `_extract_text` da moderação ignora partes em lista ou string.
- **Prompts e recursos:**
  - o `_infer_manifest_variables` salta templates com `select`;
  - as impressões digitais dos prompts incluem caminhos absolutos;
  - `load_resources(extensions={"md"})` não carrega nada;
  - o `TextSerializer` levanta `TypeError` cru numa `date`.
- **Tools:**
  - o `~utilizador` cru em `read_file`, `list_directory` e `search_files`;
  - o `run_command` aceita 600 s contra os 120 s do executor (agora documentado);
  - as guardas de tamanho do `python_repl` (vectores novos na RC53).

## 2026-10-17 · CI dos PRs #73 e #74 (Claude, a pedido do dono)

### Um `complete_sync` numa thread de um flow iterado às vezes não dá eventos, só em Linux → sem tarefa

`tests/flow/test_flow_streaming.py::TestTokensInAFlow::test_a_sync_call_from_a_thread_streams_too`
falha de vez em quando no CI Ubuntu (3.13 e 3.14), nunca em macOS: em `main` (`3ebbc6a`, `5329293`)
e no #74 (`fb1a81a`), três vezes em 40 runs.

```
assert [event.llm_event.text for event in streamed if event.llm_event] == ["Hel", "lo"]
AssertionError: assert [] == ['Hel', 'lo']
```

- Não se reproduz em macOS: 300 vezes isolado, sob carga de CPU e 25 vezes com cobertura, sempre verde.
- Pela leitura, a entrega está ordenada: o sink da thread agenda cada evento com
  `call_soon_threadsafe` antes de o `to_thread` agendar o seu resultado no mesmo loop, por isso
  os eventos chegam antes de o step acabar (`live` ainda verdadeiro). Uma lista vazia aponta
  antes para uma chamada que falhou na thread, e o teste não olha para o erro do step.
- Próximo passo: reproduzir em Linux (Docker ou o CI) com a asserção a mostrar os tipos de evento
  e o erro do step.
- **Resolvido no #76 (`67d6a63`), e a leitura acima estava errada.** Desde a gh-105836 (CPython
  3.13.12+ e 3.14), `_chain_future` põe o resultado de um `to_thread` sem volta do loop quando o
  worker acaba antes de o `wrap_future` ligar o callback, e um `complete_sync` que bloqueia a thread
  do loop faz o mesmo em qualquer versão: o step acabava antes de os `deliver` correrem. O sink
  passou a pôr o evento na fila do step ele próprio, sob um lock que o fim do step também toma.

## 2026-12-22 · Protótipo com o Pydantic AI (Claude, a pedido do dono)

### A escrita na cache da OpenAI não é contada (GPT-5.6 e seguintes) → corrigido a 2026-12-22 (PR #81)

`_extract_usage` (`core/_providers/_responses.py`) lê `cached_tokens` mas não
`input_tokens_details.cache_write_tokens`, que a OpenAI devolve e a tabela de preços já cobre
(`cache_write`, 1,25x a entrada). Esses tokens contam como entrada normal, e o custo sai baixo.

- Medido ao vivo em `gpt-6-luna`, com um prompt novo de ~5 240 tokens: o SDK devolve
  `cache_write_tokens: 5238`; o toolkit diz `cache_write_tokens=0` e $0,000527; o Pydantic AI, num
  pedido equivalente, diz $0,000658. O toolkit conta menos 20%.
- O adaptador da Meta usa a mesma função; não foi medido.
- Corrigido: os dois adaptadores da OpenAI lêem os tokens escritos. Ao vivo, o custo passou a ser
  igual ao do Pydantic AI.

### Sob `reserve="strict"`, o relatório não diz que limite parou a execução → corrigido a 2026-12-22 (PR #81)

Quando a reserva da chamada seguinte não cabe, a execução pára com o erro `admission denied: cost`,
mas `report.over_budget` é `False` e `report.breached` é `()`: `_breached`
(`toolkit/budget/_report.py`) só vê os limites já atingidos. O exemplo do `README.md`, que usa
`reserve="strict"`, imprime então "stopped by: nothing".

- Reprodução: `blackboard/prototypes/2026-12-pydantic-ai/limites.py`, cenário 1, "toolkit, estrito".
- Corrigido: `breached` traz também o limite que recusou a chamada (`FlowResult.denied_by`).

## 2026-12-22 · Actualização dos SDKs e dos modelos (Claude, a pedido do dono)

### A reserva estrita não conta com o preço da escrita na cache → corrigido, confirmado a 2026-12-23

A reserva de uma chamada (D49) usa o preço normal da entrada. Um modelo que cobra 1,25x pelos
tokens que escreve na cache (OpenAI desde o GPT-5.6, Gemini 4 a partir de 2027-01-12) pode custar
até 25% mais do que a parte da entrada que foi reservada.

- Exemplo: um prompt novo de 100 000 tokens em `gpt-6.2-sol` reserva $0,20 de entrada e custa $0,25.
- Hipótese: reservar a entrada ao maior dos dois preços, nos modelos com cache automática.

### O Gemini vai cobrar a escrita na cache e o SDK não a reporta → sem tarefa, rever até 2027-01-12

A partir de 2027-01-12 a Google cobra 1,25x pelo que os modelos Gemini 4 e o Helium escrevem na
cache. A tabela de preços já muda nesse dia, mas o `google-genai` 3.12 não devolve quantos tokens
foram escritos, e o custo vai sair baixo em prompts novos e longos.

- Dá para desligar a escrita por pedido (`GenerateContentConfig.cache_control`, modo `off`).
- Próximo passo: ver, na primeira semana de Janeiro, se uma versão nova do SDK traz o campo.

### `strip_tools_on_final` dá um 400 nos Claude mais recentes → sem tarefa, decisão do dono

O Opus 5.6, o Sonnet 5.6, o Fable 5.2 e os Mythos 5.1 e 5.2 recusam um pedido em que a lista de
tools mudou depois de o modelo pensar. A opção manda uma lista vazia no último turno. Por agora só
a docstring e os docs avisam.

- Hipótese: mandar as mesmas tools com `tool_choice="none"`, que esses modelos aceitam. Muda o que
  a opção promete ("o modelo não vê tools") e um teste existente.
- Confirmado na documentação a 2026-12-23, sem pedido ao vivo: o `tool_choice` não conta como
  mudança do histórico. O Opus 5.5, o Sonnet 5.5, o Haiku 5.5 e o Fable 5.1 também podem dar o 400,
  e a docstring e os docs não os referem
  (https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks).

## 2026-12-22 · Os três achados altos da revisão de 2026-10-11, fechados (Claude, a pedido do dono)

- **RC01** → o `Agent.as_step(name=, task=)` corre o agente num estado seu, feito pelo `init_state`,
  e devolve só `answer` e `response`. O `Flow.as_step(name=)` continua a partilhar o estado, de
  propósito. Testes: `tests/agents/test_agent_as_step.py`.
- **RC10** → cada adaptador diz o limite de saída que o pedido leva (`output_token_bound`), e é esse
  que o meter reserva. Um pedido sem limite é recusado sob `reserve="strict"` e sob um tecto
  partilhado, a não ser que a saída do modelo seja grátis. Testes:
  `tests/test_output_token_bounds.py`.
- **RC46** → os `rowspan` e `colspan` de uma página gastam de um só orçamento de 500 000 caracteres,
  também os das tabelas dentro de células (`_tables.SpanBudget`). Testes:
  `tests/toolkit/test_wiki_html.py`.
- **RC11** já estava resolvido pela D67; a sonda `probe_no_usage.py` ficou.

### Dois agentes em paralelo escrevem a mesma `answer` → por decidir pelo dono (documentado)

Numa vaga paralela, o estado fica com a resposta do último agente declarado: um terceiro agente que
junte as duas não as encontra no estado, só em `result.results[nome].value`, depois do run.

- Exemplo: dois investigadores em paralelo e um redactor que depende dos dois.
- Hipótese: um `as_step(answer_key=...)`, ou deixar a resposta também sob o nome do step.

## 2026-12-23 · Investigação sem custos, a pedido do dono (Claude)

O dono pediu para anotar tudo o que se encontrar, sem corrigir: cada achado será depois analisado um
a um e corrigido se existir mesmo. As sondas são locais (`FakeProvider`, `prepare()`, servidor de
loopback); cada uma passou a teste do repositório e foi apagada. Os IDs `RD` são desta investigação, e a
gravidade é a de quem investigou: alto, médio, baixo.

### Achados de Outubro que continuam presentes

Corridos de novo a 2026-12-23 sobre `32ee615`, com as sondas de `2026-10-review` e a rede bloqueada.
Continuam: RC02, RC03, RC04, RC05, RC08, RC09, RC12, RC13 (Anthropic, compatível e Responses), RC14,
RC15, RC17, RC18, RC19, RC22, RC31, RC32, RC33, RC34, RC38, RC39, RC40, RC41, RC47, RC48, RC49, RC51,
RC52, RC53, RC54, RC56, RC57, RC61 e RC63, e o `~utilizador` que não existe (2026-10-04). A RC11 está
corrigida. Na RC63, o wheel leva hoje 77 ficheiros do `nanope` em 293, 3,5 dos 5,8 MB, e
`import ai_arch_toolkit.nanope.research_center` continua a dar `ModuleNotFoundError`. Os outros `RC`
sem nota de correcção não foram repetidos nesse dia.

### Achados novos

Nenhum tem tarefa. "Provado" quer dizer que uma sonda o mostrou; "pelo código" quer dizer que só foi
lido.

#### Custos, orçamento e lotes

- **RD01 [alto, provado] → corrigido a 2026-12-23 · A reserva estrita conta quatro caracteres por token, e há textos que gastam
  mais.** `_worst_case.py` (`CHARS_PER_TOKEN`). Contado pelo endpoint gratuito da OpenAI com o
  `gpt-6.2-sol`:

  | Texto | Caracteres | Tokens reservados | Tokens reais | Real ÷ reservado |
  |---|---|---|---|---|
  | Inglês | 2 780 | 695 | 507 | 0,73 |
  | Português | 2 940 | 735 | 627 | 0,85 |
  | JSON com números | 1 440 | 360 | 867 | 2,41 |
  | Chinês | 780 | 195 | 546 | 2,80 |

  Exemplo: 400 000 caracteres desse JSON reservam 0,20 $ de entrada e custam cerca de 0,48 $. Um
  orçamento estrito, ou um tecto partilhado, de 0,25 $ deixa a chamada passar.
  **Resolução:** a reserva lê o próprio texto (`core/_input_bound.py`): três letras minúsculas por
  token, um token por qualquer outro carácter ASCII, dois ou três fora dele. Medido sem rede com o
  tiktoken em 19 textos: só ficam por baixo letras ao acaso e amárico. Testes:
  `tests/test_input_bound.py`.
- **RD02 [médio, provado] → corrigido a 2026-12-23 · Um documento reserva 4 000 tokens, tenha o tamanho que tiver.**
  `MEDIA_TOKEN_ALLOWANCE`. Exemplo: um PDF de 3 MB sob `max_cost=0.10` e `reserve="strict"`; a
  resposta diz 300 000 tokens de entrada, a chamada foi aceite e ficaram gastos 0,60 $. Sonda:
  `anthropic_costs.py`.
  **Resolução:** um PDF reserva 6 000 tokens por página (as páginas contam-se no ficheiro, também
  nos comprimidos), uma imagem pelo seu tamanho, um documento de texto como texto. Um documento dado
  por URL continua sem medida: reserva 12 000 tokens, e os docs dizem-no.
- **RD03 [médio, provado] → corrigido a 2026-12-23 · Os pedidos falhados de um lote da OpenAI desaparecem.** `batch_output` só lê
  o `output_file_id`; a OpenAI escreve os falhados e os expirados no ficheiro do `error_file_id`
  (https://developers.openai.com/api/docs/guides/batch). Exemplo: num lote com um pedido bom e um
  falhado, `batch_results()` devolve só o bom; com todos falhados devolve uma lista vazia, sem erro.
  Sonda: `openai_batch.py`.
  **Resolução:** o `batch_results` lê também o ficheiro dos erros; cada pedido falhado é um
  resultado com `error`. Um lote recusado à entrada fica no log.
- **RD04 [baixo, provado] → corrigido a 2026-12-23 · Uma linha com erro no ficheiro de saída deita fora o lote inteiro.** Com
  `status_code` 400 numa linha, `batch_results()` levanta `ResponseError ... 'NoneType' object is not
  iterable` e perdem-se também as boas. Pela documentação os erros vão para o outro ficheiro, por
  isso pode nunca acontecer. Sonda: `openai_batch.py`.
  **Resolução:** cada linha que não se consegue ler é o seu próprio erro, e as boas ficam.
- **RD05 [baixo, provado] → corrigido a 2026-12-23 · A cache de uma hora da Anthropic é cobrada como a de cinco minutos.** Com
  `CachePart(ttl="1h")`, 100 000 tokens escritos dão 0,25 $ no toolkit e 0,40 $ na tabela da Anthropic
  (2× a entrada). A resposta traz `cache_creation.ephemeral_1h_input_tokens`, que não se lê. Só o
  cabeçalho do TOML dos preços o diz. Sonda: `anthropic_costs.py`.
  **Resolução:** novo contador `Usage.cache_write_1h_tokens`, cobrado a 2× a entrada; a reserva
  conta com ele. A OpenAI não diz que duração usou, por isso as 12 horas dela continuam ao preço das
  curtas.
- **RD06 [baixo, provado] → corrigido a 2026-12-23 · Gemini 4, resposta longa: uma falha numa continuação conta como não
  cobrada.** Só com `max_output_tokens` acima de 65 536, quando o SDK pede em vários pedidos. Exemplo:
  o primeiro traz 65 536 tokens, o segundo dá 500: o meter fica com 0 $ conhecidos e 0 $ incertos.
  Sonda: `gemini_wire.py`.
  **Resolução:** num pedido em várias partes, uma falha depois da primeira é incerta, e fica
  limitada pelo pior caso.

#### O que os adaptadores mandam

- **RD07 [médio, provado] → corrigido a 2026-12-23 · O resultado de uma tool é relido como JSON no Gemini.** `_function_response`.
  O texto `"3.10"` chega ao modelo como `3.1`; `"1e999"` vira infinito; `"NaN"` sai na rede como
  `NaN`, que não é JSON; `"null"` vira nada; chaves repetidas perdem-se. Exemplo: uma tool que
  responde a versão do Python `3.10` diz ao modelo `3.1`. Sonda: `gemini_wire.py`.
  **Resolução:** o texto de uma tool vai ao Gemini tal como veio; só um objecto ou uma lista JSON
  que se lê e se escreve sem perder nada vai como JSON. Testes em `tests/test_parts.py`. Estrutural:
  ver E05.
- **RD35 [médio, pela documentação] → corrigido a 2026-12-23 · Uma conversa começada noutro modelo não continua no Gemini 3.** As
  chamadas a tools de outro modelo não trazem a assinatura que o Gemini 3 exige, e o pedido leva um
  erro 400. Exemplo: uma conversa do Claude com uma tool, continuada no Gemini por fallback. Encontrado
  a 2026-12-23, ao corrigir a RC26. Não foi confirmado com uma chamada real.
  **Resolução:** a primeira chamada reconstruída leva a marca que a Google documenta para este caso.
  Falta confirmar com uma chamada real.
- **RD08 [baixo, provado] → corrigido a 2026-12-23 · Pequenos erros de forma** (sonda: `wire_shapes.py`): um resultado de tool com
  uma imagem numa lista vai como o `repr` do Python (com os bytes) na OpenAI e nos compatíveis;
  `tool_choice` vai sem tools nos compatíveis e na Anthropic; uma mensagem vazia do assistente vai
  como `content: ""` à Anthropic; os compatíveis ignoram `thinking_effort` sem `thinking=True`, sem
  avisar; os argumentos de tool repetidos escapam os acentos (`ação` → `\u00e7\u00e3`), o que gasta
  mais tokens; `max_tokens=0` não é validado; a xAI manda um `role` desconhecido como `user`, e os
  outros recusam-no.
  **Resolução:** tudo passa por um leitor único do conteúdo (`core/_parts.py`): imagens em
  resultados, `tool_choice` sem tools, mensagens vazias, `thinking_effort` sozinho, acentos,
  `max_tokens=0` e o `role` da xAI. Testes em `tests/test_parts.py`, `test_llm.py` e nos de cada
  adaptador. Estrutural: ver E05.

#### Agentes e flows

- **RD09 [alto, provado] → corrigido a 2026-12-23 · Quando o modelo executor falha, o agente diz que correu bem.** As
  estratégias que correm um ReAct por dentro (`reflexion`, `plan_execute`, `llm_compiler`,
  `self_discovery`, `lats`, `generate_review` com tools) ficam só com o texto. Com o executor
  sempre a dar 503,
  `AgentResult.errors` fica vazio e `final_result.error` é `None`:

  | Estratégia | `text` devolvido |
  |---|---|
  | `reflexion` (avaliador que dá 0,9), `self_discovery` | `""` |
  | `generate_review` (revisor que diz ACCEPT) | `""` |
  | `plan_execute`, `llm_compiler`, `lats` | a resposta que o modelo final escreve sem ter resultados nenhuns |

  O erro só está nos filhos do trace; `docs/agents.md` diz que os erros do laço interior ficam lá, mas
  não que a resposta pode vir de nada. Sonda: `agents_failures.py`.
  **Resolução:** o ciclo interior devolve o seu erro (`ReactRun.error`). `reflexion`,
  `self_discovery` e `generate_review` falham com ele; `plan_execute`, `llm_compiler` e `lats`
  seguem com o que correu bem e falham se nada correu. Testes:
  `tests/agents/test_inner_failures.py`. Ver a nota estrutural E02.
- **RD10 [médio, provado] → corrigido a 2026-12-23 · Um plano que não está escrito como `1. texto` é ignorado em silêncio.**
  `plan_execute`: com `1) faz`, `**1.** faz`, `Step 1: faz` ou `1.` indentado não há passos, nenhuma
  tool corre, e a resposta final sai com `errors=()`. O mesmo acontece no `llm_compiler` com tarefas
  que dependem uma da outra em círculo, no `tot` sem lista numerada, e no `rewoo` com `#E1: look[x]`
  ou uma tool que não existe; ainda no `rewoo`, `#E1 = look[a[0] and b]` corre com `a[0`, cortado no
  primeiro `]`. Sonda: `agents_failures.py`.
  **Resolução:** os planos lêem-se nas formas em que os modelos os escrevem, um plano sem lista é um
  passo, e tarefas que esperam umas pelas outras são um erro. Ver a nota estrutural E03.
- **RD11 [baixo, provado; já registado a 2026-10-02 ("Tarefa multimodal em texto")] → corrigido a 2026-12-23 · Sete estratégias passam uma tarefa com imagem a texto.** `str(task)` manda
  `"['what is this', ImagePart(source=b'\x89PNG...` ao modelo. Confirmado no `plan_execute`; as
  outras têm a mesma linha no `*_initial_state`. Sonda: `agents_failures.py`.
  **Resolução:** as estratégias que só lêem texto recusam uma imagem ou um documento antes de
  qualquer chamada. Ver a nota estrutural E04.
- **RD12 [baixo, provado] → corrigido a 2026-12-23 · Erros de um step mal escrito dizem outra coisa.** Um step que devolve `None`
  dá "Step timed out" sem haver timeout; um que devolve texto rebenta o run com `AttributeError: 'str'
  object has no attribute 'is_error'`; uma função que não é `async` dá "object Result can't be used in
  'await' expression"; uma excepção sem texto deixa o erro vazio (`""`), e assim fora de
  `AgentResult.errors`. Sonda: `agents_failures.py`.
  **Resolução:** um step que não devolve um `Result`, ou que não é `async`, diz-o pelo nome.
- **RD13 [baixo, provado] → corrigido a 2026-12-23 · Um avaliador `async` na `reflexion` não é recusado ao construir.** Falha a
  meio, já com chamadas pagas: `'>=' not supported between instances of 'coroutine' and 'float'`.
  Sonda: `agents_failures.py`.
  **Resolução:** um avaliador `async` é recusado quando o flow é construído (também na `lats`).
- **RD14 [baixo, provado] → corrigido a 2026-12-23 · O estado final do `react` não tem a resposta nas mensagens.** `messages` fica
  sem o último turno do assistente; quem continuar a conversa a partir do estado perde-o. Sonda:
  `agents_failures.py`.
  **Resolução:** as `messages` finais trazem a resposta do assistente.

- **RD21 [médio-baixo, provado] → corrigido a 2026-12-23 · O `Agent.as_step()` perde a tarefa quando o estado de fora já tem
  `messages`.** `_agent.py` (`_state_from`). Exemplo: com `task="DO THIS"` e uma conversa antiga no
  estado, o modelo só recebe a conversa antiga, que acaba na fala do assistente. Sonda:
  `agents_failures.py`.
  **Resolução:** o agente pergunta a tarefa no fim da conversa que já existia. Ver a nota estrutural
  E01.
- **RD25 [baixo, provado, desenho] → por decidir pelo dono · Com `on_exhausted="continue"`, um agente que falha deixa no estado a
  resposta do anterior.** Exemplo: o primeiro responde "one", o segundo falha, e o revisor recebe
  "Review: one" sem saber que o segundo não respondeu. Sonda: `agents_failures.py`.
  **Resolução:** O comportamento está nos docs e fixado por um teste que já existia. Ver a lista de
  decisões no fim deste ficheiro.

#### Aprovações

- **RD17 [alto, segurança, provado] Só a palavra exacta `"denied"` impedia uma tool perigosa** →
  corrigido a 2026-12-23, por commitar. A `ApprovalGate` perguntava se a decisão era uma recusa, não se
  era uma aprovação. Com `"rejected"`, `"Denied"`, `"pending"`, `""` ou `None`, a tool corria, e a
  auditoria da mesma chamada dizia `approved: false`. Agora só `"approved"` a deixa correr; qualquer
  outro estado é uma recusa, com um aviso no log. Testes em `tests/test_tools_group.py`
  (`TestApproval`), que falhavam antes; a sonda foi apagada.
- **RD18 [baixo, provado] Um handler que devolvia `True`, `False` ou `None` não dava um erro claro** →
  corrigido a 2026-12-23, por commitar. A tool não corria, mas o modelo lia "'bool' object has no
  attribute 'to_dict'" e o `ToolGroup.execute` levantava o `AttributeError`. Agora é uma recusa, mesmo
  com `True`, e a auditoria diz "The approval handler returned bool, not an ApprovalDecision".

#### Memória

- **RD19 [médio, provado] → corrigido a 2026-12-23 · As tools de memória cortam as memórias a 100 caracteres, sem o dizer.**
  `toolkit/memory/_tools.py`: `recall` e `explore_memory` mostram os primeiros 100 e nenhuma tool lê o
  resto. Exemplo: de uma nota de 140, perde-se "…fails is Marta, extension 4471, never Rui". Sonda:
  `memory.py`.
  **Resolução:** uma lista mostra 500 caracteres de cada memória e diz quantos faltam; o
  `explore_memory` mostra a memória inteira. Exemplo: a nota com "Marta, extension 4471" lê-se toda.
- **RD20 [médio, provado; o 400 é da regra documentada da Anthropic, não testado] → corrigido a 2026-12-23 · O `MemoryMiddleware`
  grava e injecta em cada chamada, não em cada pergunta.** Numa pergunta com duas tools ficam três
  memórias, duas com resposta vazia, e a própria pergunta volta como "Relevant memories: - ping it".
  O `system` muda a cada volta: perde-se a cache do prompt, e os Claude que recusam um `system`
  alterado sob um bloco de raciocínio (Opus 5.6, Sonnet 5.6, Fable 5.2, Mythos) devem responder 400.
  Junta-se à RC39. Sonda: `memory.py`.
  **Resolução:** as memórias procuram-se uma vez por pergunta e o `system` fica igual em todas as
  voltas; só a resposta final se grava. Exemplo: "ping" com duas tools deixa uma memória, não três.
  Causa estrutural: E08 (o middleware vê chamadas, não perguntas).
- **RD22 [médio, provado; já registado a 2026-10-02] → corrigido a 2026-12-23 · O `consolidate()` apaga memórias diferentes.** Os
  factos `{"items": ["milk"]}` e `{"items": ["bread"]}` ficam reduzidos ao primeiro, e uma regra com o
  mesmo texto de um facto desaparece. Sonda: `memory.py`.
  **Resolução:** dois nós só são iguais com o mesmo tipo e o mesmo conteúdo inteiro; o que fica
  herda as ligações dos outros.
- **RD23 [baixo] → corrigido a 2026-12-23 · Datas, gravação e pesquisa.** Provado (`memory.py`): `between` com datas sem fuso dá
  `TypeError`; uma memória com uma data não se grava (`TypeError`); um grafo gravado com embeddings de
  outro tamanho faz a pesquisa levantar `ValueError`. Provado numa sonda descartável: gravar por cima
  de um link troca o link por um ficheiro, e as permissões passam a `0600`. Pelo código: `list(type=…, limit=…)` percorre um
  `set`, por isso o que o `limit` guarda varia entre processos.
  **Resolução:** horas sem fuso lêem-se em UTC; datas gravam-se em texto ISO; memórias de outro
  modelo ficam de fora com aviso; um link continua link e as permissões mantêm-se; o `limit` segue a
  ordem de escrita.

#### Respostas estranhas e texto

- **RD24 [médio, provado] → corrigido a 2026-12-23 · Um servidor compatível que responde 200 com um corpo de erro conta como
  sucesso.** Exemplo: `{"error": {"message": "No credits left"}}` dá `text=''` e `errors=()`; a
  mensagem perde-se. O mesmo no Gemini, onde é menos provável. Sonda: `answers.py`.
  **Resolução:** um erro no corpo de um 200 passa a `APIError`, `RateLimitError` ou `ResponseError`,
  conforme o código; uma resposta sem escolhas é `ResponseError`.
- **RD26 [médio-baixo, provado] → corrigido a 2026-12-23 · Uma resposta que não cumpre o esquema chega como sucesso.** Com um
  modelo `a: int`, a resposta `{"a": "x"}` dá `parsed={'a': 'x'}`, um dicionário em vez do modelo, e
  texto sem JSON dá `None`; só há um aviso no log. `docs/llm.md` promete a instância do modelo; o
  comportamento só está na docstring de `parse_structured`. Sonda: `answers.py`.
  **Resolução:** o motivo fica em `Response.parse_error`, novo. O `parsed` não mudou, para não
  partir quem o usa.
- **RD27 [médio-baixo, provado] → corrigido a 2026-12-23 · Meio emoji num resultado de tool estraga a conversa.** `json_extract`
  sobre `"ok \ud83d"` responde com sucesso, e todos os pedidos seguintes com esse histórico falham
  antes de sair, com `UnicodeEncodeError` (Anthropic, OpenAI e compatíveis). Sonda: `answers.py`.
  **Resolução:** o texto do pedido é limpo antes de chegar ao adaptador: meio carácter vira
  `U+FFFD`.
- **RD34 [baixo, provado] → corrigido a 2026-12-23 · O `Retry-After` escrito como data é ignorado no core.** Com
  `Wed, 21 Oct 2026 07:28:00 GMT` a espera é a normal, cerca de um segundo; em segundos funciona.
  **Resolução:** a data é lida, e um valor negativo ou infinito não conta.

#### Tools

- **RD28 [baixo, provado] → corrigido a 2026-12-23 · Alguns tipos de parâmetro são anunciados como texto.** `Sequence[str]`,
  `Mapping` e `set[str]` saem como `string`: um modelo que obedece manda `"a,b"` e a tool conta três
  elementos. `date`, `Path` e `Decimal` chegam como texto. Uma lista em texto JSON (`"[1,2]"`) passa
  a validação de `list[int]`. Mesma família da RC31. Sonda: `small_tools.py`.
  **Resolução:** `Sequence`, `Mapping`, `date`, `Decimal`, `UUID`, `Path`, conjuntos, tuplos,
  dataclasses e `Enum` têm o schema do que são, e o valor chega à função convertido
  (`core/_tools/_convert.py`). Testes: `tests/test_tools_convert.py`, `tests/test_tools_schema.py`.
- **RD29 [baixo, provado] → corrigido a 2026-12-23 · Um exemplo na docstring substitui a descrição de um parâmetro.** Com
  `Example:` depois de `Args:`, a linha `a: shadow` do exemplo passa a ser a descrição de `a`. Sonda:
  `small_tools.py`.
  **Resolução:** A secção `Args:` acaba no cabeçalho de outra secção ou na primeira linha mais à
  esquerda do que os parâmetros. Testes em `tests/test_tools_schema.py`.
- **RD30 [baixo, provado] → corrigido a 2026-12-23 · Respostas erradas ou enganadoras de tools pequenas.** `base64_decode` ignora
  caracteres inválidos (`aGVs*bG8=` → `hello`) e não aceita a variante de URL; `unit_convert` aceita
  temperaturas abaixo do zero absoluto e lê `Mg` como miligrama; `math_eval` dá
  `99999999999999991611392` para `1e23`, um número complexo para `(-8)**(1/3)`, e não diz que os
  ângulos são em radianos; `csv_read` deixa a marca BOM no primeiro cabeçalho. Sonda: `small_tools.py`
  (menos o CSV).
  **Resolução:** As respostas de todas as tools do exemplo foram corrigidas; o "ângulos em radianos"
  está na descrição que o modelo lê, e há `radians()` e `degrees()`. Testes: `test_math.py`,
  `test_text.py`, `test_json.py` em `tests/toolkit/`.
- **RD31 [baixo, provado] → corrigido a 2026-12-23 · O Muse Image 2.0 desenha outra proporção em 184 casos.** Exemplo: pede-se
  `2:7` a `512` e o pedido leva `288x960`, que é 3:10. Os outros modelos ficam a menos de 5 %. Sonda:
  `small_tools.py`.
  **Resolução:** Quando o arredondamento passa um limite de pixels, muda a aresta que deixa a
  proporção mais perto da pedida. Um teste percorre todas as proporções de 1:21 a 21:1 (erro abaixo
  de 5 %).

#### Segredos e moderação

- **RD32 [médio-baixo, segurança, provado] → corrigido a 2026-12-23 · A redacção deixa passar mais segredos** do que os registados
  a 2026-10-02: tokens do GitHub (`ghp_…`), chaves da AWS (`AKIA…`), do Slack (`xoxb-…`), JWT,
  `Authorization: Basic …`, `https://user:senha@host`, `{"password": "hun ter2"}` em texto JSON, e as
  chaves `passwd`, `pwd`, `credential` e `cookie`.
  **Resolução:** Padrões novos para esses segredos e chaves; os contadores de tokens ficam legíveis.
  É uma lista de formas conhecidas: nunca será completa (nota estrutural E10).
- **RD33 [baixo, provado] → corrigido a 2026-12-23 · Moderação.** Com ReAct, a pergunta é moderada em cada volta (duas vezes, com
  uma tool), e o resultado da tool nunca é visto pelo moderador. O `LLMModerator` lê
  `"flagged": "false"` como verdadeiro, parte `"categories": "Violence"` em letras, e uma resposta
  dentro de um bloco de código conta como falha, o que bloqueia o texto.
  **Resolução:** A pergunta é moderada uma vez por volta de tools, `tool_results=True` modera o que
  as tools devolvem (desligado por omissão), e o `LLMModerator` lê `"false"`, uma categoria só e
  blocos de código.

#### Repositório e documentação

- **RD15 [baixo, provado] → corrigido a 2026-12-23 · O Dependabot falha sempre**: diz que falta `package-ecosystem: "bun"` num
  `.github/dependabot.yml`, que não existe; a causa é o `bun.lock` do `nanope`. Há 23 alertas abertos,
  o mais grave no `vite` 8.2.2 (corrigido em 8.2.5); também `react-router` (8.5.1), `virtualenv`
  (21.14.9) e `pillow` 13.0.0 (sem correcção publicada).
  **Resolução:** O `.github/dependabot.yml` declara o ficheiro `bun` (só correcções de segurança) e
  actualiza as actions uma vez por mês. Só se confirma quando o Dependabot correr no GitHub.
- **RD16 [baixo, pelo código] → corrigido a 2026-12-23 · `docs/cost-control.md` diz que os preços cobrem o modo rápido**, mas
  nenhuma chamada medida usa essas tarifas: `price()` nunca passa `is_fast`.
  **Resolução:** os docs já não o prometem: nenhum adaptador pede o modo rápido, por isso as tarifas
  só servem o `pricing.estimate_cost(is_fast=True)`.

#### Verificado sem encontrar problemas

- A suite completa sem chaves: 8 922 testes passam (8 797 + 125 de integração).
- 4 540 flows aleatórios, com falhas, limites de paralelismo e prazos: resultados, estado e eventos
  certos. 3 218 rondas de metering em paralelo: nada fica reservado no fim.
- Um tecto partilhado de 30 chamadas entre 20 threads deixa passar exactamente 30.
- 185 129 páginas HTML aleatórias não rebentam o leitor; a sandbox do `python_repl` recusou tudo o que
  se tentou; os layouts XML e JSON dos prompts escapam as variáveis; o `ai-arch` dá sempre um erro
  legível.

## 2026-12-23 · Causas estruturais e decisões por tomar (Claude, a pedido do dono)

O dono pediu para corrigir tudo e apontar, à parte, o que nasce do desenho. Cada linha tem remendo e
testes; a causa continua, e outro defeito igual pode aparecer enquanto ela existir.

### Causas estruturais

| Nota | Causa | Defeitos que deu | O remendo | Solução de raiz a pensar |
|---|---|---|---|---|
| E01 | As estratégias escrevem todas no mesmo estado, com nomes privados iguais. | RC01, RD21, RC65 | O agente dentro de um flow corre num estado seu; cada run limpa as suas chaves. | Um espaço de nomes por estratégia. |
| E02 | O ciclo interior de cada estratégia devolvia só texto: um erro lia-se como resposta. | RD09, RC68 | O `run_react` devolve o erro, e cada estratégia decide à mão. | Um resultado com tipo (resposta, erro, esgotado) e um só sítio que decide. |
| E03 | Os planos são texto livre, lidos com expressões regulares. | RD10 | Leitura mais tolerante, e um plano que não se lê é um erro. | Pedir o plano com `output_schema`. |
| E04 | A tarefa é metida dentro do texto do prompt. | RD11 | Imagens recusadas antes de qualquer chamada, salvo no `react` e no `completion`. | Mandar a tarefa como mensagem própria. |
| E05 | Cada adaptador lia o conteúdo à sua maneira. | RD07, RD08, RC13 | Um só leitor, `core/_parts.py`. | Feito; falta que um teste proíba leituras à parte. |
| E06 | Os clientes assíncronos dos SDKs ficam presos a um loop, e cada chamada `_sync` abre o seu. | RC12 | Um cliente por loop vivo. | Um só loop de fundo para as chamadas `_sync`. |
| E07 | Os hooks recebem o pedido e devolvem outro, reconstruído à mão; e só viam os sucessos. | RC15, RC27 | O que um hook deixa de fora é reposto; há um `on_error`. | Hooks que devolvem só as mudanças. |
| E08 | O middleware vê chamadas ao modelo, não perguntas nem runs. | RD20, RD33 | A memória reconhece a pergunta pelo texto e guarda só a resposta final. | Um ponto de extensão por run do agente. |
| E09 | O `python_repl` e o Jinja correm dentro do processo: o tempo e a memória não se cortam. | RC53, RC43 | Limites no tamanho de cada operação. | Um processo filho com limites do sistema. |
| E10 | A redacção de segredos procura formas conhecidas. | RD32 | Mais formas. | Marcar o segredo na origem (quem o lê regista o valor). |
| E11 | Há dois conversores de HTML para texto. | RC50 | Corrigidos os dois. | Um só. |
| E12 | Há helpers iguais em 32 módulos de tools. | RC62 | Os que divergiam foram juntos. | Um módulo comum de leitura de campos. |
| E13 | O executor de flows é uma classe com ciclo de vida, escalonamento e registo misturados. | RC66, RC03 | O `FlowResult` recebe do executor o que não sabe calcular. | Separar escalonador, registo e ciclo de vida. |
| E14 | A fronteira entre `core` e `toolkit` nos flows não é limpa. | RC67 | Nenhum. | Decidir se o `core` sabe de grafos de passos. |
| E15 | Módulos todos ao mesmo nível, com ciclos de imports partidos dentro de funções. | RC70 | Nenhum. | Subpacotes por assunto. |
| E16 | Os testes de fio usam internos privados dos SDKs. | RC73 | Nenhum: uma versão nova pode parti-los. | Testar pelo transporte HTTP. |
| E17 | Os tokens de um pedido só se sabem ao certo no fornecedor. | RD01, RD02 | Um limite por cima, por classes de caracteres; o que não se mede (um documento por endereço) é recusado com tecto estrito. | Contar no fornecedor antes de mandar, com o custo de mais um pedido. |
| E18 | O SDK continua uma resposta com pedidos que o toolkit não vê. | RD06 | Cada continuação conta no custo. | Fazer as continuações no toolkit. |
| E19 | O grafo guardava uma cópia do que o backend já tem, e as duas divergiam. | Lista de 2026-10-02 | A cópia saiu. | Feito. |
| E20 | O `nanope` está fora do ruff e do pyright, usa partes privadas do toolkit, e os testes dele saltavam quando não importava. | RC63, 30.º caso | Os testes correm sempre, há um do `research_center` de ponta a ponta, e o `check_package.py` importa-o. | As demonstrações usarem só a API pública, e entrarem no pyright. |

Na E17, o limite por cima não cobre texto que nenhum modelo de linguagem escreve: letras minúsculas ao
acaso passam-no em 62 %, e o amárico em 41 %.

Ficam sem forma `_sync`, de propósito, o que só o toolkit chama: hooks, adaptadores, backends e índices.

### Problemas que as próprias correcções criaram

Três revisões compararam o código antigo com o novo, com os mesmos dados, e mostraram 29 casos em que
o novo estava pior: 10 nas tools, 10 nos agentes, flows e prompts, 9 no núcleo, e alguns menores. O 30.º
apareceu a 2026-12-24, nas demonstrações do `nanope`, que as revisões não viram. Estão corrigidos, cada um com um teste que falha no código de antes da revisão; só o `csv_read` repetido num
grupo é de propósito, e ficou nas notas de actualização. Porque apareceram:

| Porquê | Exemplos | O que evita repetir |
|---|---|---|
| **Uma leitura mais larga apanhou o que não devia.** O teste novo cobria a forma nova, não o texto à volta dela. | As notas depois de um plano corriam como tarefas (`_llm_compiler`, `_rewoo`, `_common`); `max_token: 100` tapado. | Tentar primeiro a forma antiga, e a larga só se essa não ler nada. É a E03 e a E10. |
| **Uma regra nova sem ver quem já a usava.** | O orçamento estrito recusava tudo com um pricer sem preço de cache; o `stop` traduzido fazia o Grok recusar em vez de o ignorar; um passo que podia falhar parava o flow de fora; `max_output_tokens=None` recusado. | Correr os mesmos dados no código antigo e no novo antes de fechar. |
| **O caminho do meio de uma mudança.** A causa principal ficou bem, o caso ao lado não. | O `package://` sem importar falhava numa pasta sem `__init__.py`; a memória por pergunta tomava o aviso "última volta" por uma pergunta; a vedação de código dentro de uma lista escondia os títulos seguintes. | Escrever os casos ao lado antes da correcção. |
| **Estado novo dentro de um objecto.** | O `threading.Lock` impedia copiar um `LLM` (`State.fork()`); a contagem da `reflexion` ficava para o run seguinte. | O trinco é do módulo; as chaves limpam-se no fim do run. É a E01. |
| **Converter o que antes passava em bruto.** | As excepções dos tipos da aplicação saíam do executor; uma união perdia campos. | Qualquer erro de um tipo é um argumento recusado. |
| **Um uso fora do que os testes viam.** | A E19 tirou do grafo o `_type_index`, que o `research_center` lia: o `wiki_categories` e o `wiki_graph_stats` falhavam sempre. O projecto já não importava, e os testes dele saltavam. | Um teste que salta não protege: é a E20. |
| **Só provado no Python 3.13.** | No 3.14 as anotações postas à mão perdiam-se no `@tool`. | Correr a suite também no 3.14 (o CI corre-o). |

### Decisões do dono

1. **O `nanope` no pacote** (RC63) → **decidido a 2026-12-23: fica no pacote.** São 77 ficheiros e
   mais de metade do tamanho. Serve de demonstração do uso da framework, em "nano projectos"
   (dono, 2026-12-24). O `research_center` e o agente configurável voltaram a funcionar nesse dia.
   Por testar: o `bbeh` com o extra `bench`, e a app Reflex com o extra `app`.
2. **O `strip_tools_on_final`** dá um erro 400 nos Claude mais recentes (2026-12-22).
3. **Um agente que falha com `on_exhausted="continue"`** deixa a resposta anterior no estado (RD25).
4. **O `on_timeout="halt"` com `on_exhausted="continue"`** não pára o flow.
5. **Dois agentes em paralelo** escrevem a mesma `answer` (2026-12-22).
6. **A memória vai no prompt de sistema** (RC39, RD20): custa a cache do prompt a cada pergunta.
7. **O `run_command`** herda as chaves do ambiente, e quem aprova vê até 8 KB do ficheiro a escrever (RC60).
8. **O `ToolGroup.max_calls`** conta entre runs (RC37).
9. **Imagens** em todas as estratégias, ou só nas duas de hoje (RD11).
10. **O número de nomes no topo do pacote** (RC64).
11. **A moderação dos resultados das tools** está desligada por omissão.
12. **Ficheiros versionados antigos:** `scripts/output/`, `tmp/pdfs/` e `brainstorm/`.

### Por confirmar fora desta máquina

- O caminho do `uniprot_search` (2026-09-18), com um pedido ao vivo.
- O `dependabot.yml` e o passo novo do CI, no GitHub.

## 2026-12-24 · As demonstrações do `nanope` (Claude, a pedido do dono)

Corrigido, com testes em `tests/nanope/` (99, nenhum salta):

- As oito tools que saíram nas T05 e T08, trocadas pela tabela do `CHANGELOG`. O `research_center` tem
  um `wiki_search` e um `wiki_read` seus, com os nomes das tools da Wikipédia: estas são embrulhadas
  em `_sources.py` com outros nomes, e a dica de uma página que falta nomeia a tool certa.
- O `csv_read` era oferecido e sempre recusado, mesmo com `allow_dangerous`.
- Uma falha de um agente (uma chave errada, por exemplo) acabava em "Budget exhausted".
- O `DONE` do gestor não parava nada, ao contrário do que o README dizia.
- As contagens do `research_center` liam o `_type_index`, que a E19 tirou.

Fica por fazer: o `READY_TO_WRITE` do gestor não salta a pesquisa no ciclo seguinte, que corre com o
plano "N/A".
