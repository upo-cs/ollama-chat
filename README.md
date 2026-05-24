# ollama-chat

CLI interattiva per chattare con un modello locale Ollama tramite Agno, con
supporto alla modalita `thinking`, rendering Markdown in terminale e metriche di
utilizzo dei token.

## Obiettivi

- Fornire una chat da terminale verso un modello Ollama locale.
- Mostrare separatamente, quando disponibile, il contenuto di ragionamento
  restituito da Ollama (`message.thinking`) e la risposta finale.
- Consentire l'attivazione o disattivazione della modalita `thinking` durante la
  conversazione.
- Visualizzare metriche utili a fine risposta: token di input, token di
  thinking, token di output, tempo totale, TTFT e token al secondo.
- Rendere le risposte Markdown leggibili in console, normalizzando alcuni
  simboli LaTeX comuni.

## Avvio

Prerequisiti:

- Python 3.12 o superiore.
- `uv` installato.
- Ollama installato e in esecuzione.
- Il modello scelto disponibile localmente in Ollama.

Per avviare l'applicazione con il modello di default:

```bash
uv run python ollama-chat.py
```

Per specificare un modello Ollama diverso:

```bash
uv run python ollama-chat.py --model <nome-modello>
```

Esempio:

```bash
uv run python ollama-chat.py --model gemma4:e2b
```

### Parametri

| Parametro | Default | Descrizione |
| --- | --- | --- |
| `--model` | `gemma4:e2b` | Identificativo del modello Ollama da usare. Deve essere gia disponibile localmente. |

### Comandi interattivi

Una volta avviata la chat, sono disponibili questi comandi:

| Comando | Descrizione |
| --- | --- |
| `/think` | Alterna la modalita `thinking`. |
| `/think on` | Attiva la modalita `thinking`. |
| `/think off` | Disattiva la modalita `thinking`. |
| `/think status` | Mostra lo stato corrente della modalita `thinking`. |
| `ESC` | Durante la generazione interrompe la risposta corrente e torna al prompt. |
| `exit` | Termina la sessione. |
| `quit` | Termina la sessione. |

## Architettura

Il progetto e composto da una CLI Python concentrata nel file
`ollama-chat.py`.

### Componenti principali

- `parse_args()`: legge i parametri da riga di comando, in particolare
  `--model`.
- `create_agent()`: crea un `Agent` Agno configurato con il modello Ollama.
- `OllamaThinking`: adapter del modello `agno.models.ollama.Ollama` che espone
  il campo `message.thinking` come `reasoning_content` negli eventi Agno e
  raccoglie le metriche sui token.
- `set_thinking_mode()`: aggiorna i parametri della richiesta verso Ollama,
  impostando `think` e `logprobs`.
- `render_chat_response()`: esegue lo streaming della risposta, separa thinking
  e contenuto finale, renderizza il Markdown con Rich e stampa le metriche.
- `handle_thinking_command()`: gestisce i comandi interattivi per attivare,
  disattivare o interrogare lo stato del thinking.

### Flusso di esecuzione

1. La CLI legge il modello da usare.
2. Viene creato un agente Agno con backend Ollama.
3. La chat entra in un ciclo interattivo su `stdin`.
4. Ogni messaggio utente viene inviato all'agente in streaming.
5. Gli eventi Agno vengono filtrati per estrarre:
   - contenuto di ragionamento (`reasoning_content`);
   - contenuto della risposta (`content`);
   - output finale e metriche della run.
6. La console mostra prima la sezione `Thinking`, se abilitata e disponibile,
   poi la sezione `Response`.
7. Durante lo streaming, la pressione di `ESC` chiude lo stream corrente e
   interrompe la generazione.
8. A fine risposta vengono stampate le metriche di utilizzo e performance.

### Dipendenze principali

- `agno`: orchestrazione dell'agente e integrazione con i modelli.
- `ollama`: comunicazione con il server Ollama locale.
- `rich`: rendering Markdown e testo formattato in terminale.
