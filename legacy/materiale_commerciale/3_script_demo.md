# Script della Demo — SPECTRUM Live
### Presentazione a Vigili del Fuoco / Forze dell'Ordine

> Durata: ~12–15 minuti. Tono formale ma concreto. Regola d'oro: **mostrare,
> non solo dire**. Seconda regola: **essere onesti** su cosa è prototipo e cosa
> sarà reale dopo il finanziamento. Provalo almeno 3 volte prima dell'incontro.

---

## 0. Prima dell'incontro (checklist tecnica)

- [ ] Portatile carico + alimentatore.
- [ ] Ambiente pronto: `source .venv/bin/activate`
- [ ] Demo già provata con **due sorgenti**:
  - video dello scenario del cliente (incendio/fumo per VVFF, piazza/edificio per Polizia)
  - webcam dal vivo
- [ ] Browser con **due schede già aperte**: `localhost:8000/` e `localhost:8000/hud`
- [ ] Comandi pronti in un file di testo, da copiare/incollare:
  ```bash
  # scenario su video
  python -m spectrum_live.run_server --source incendio.mp4 --model yolov8s.pt
  # demo dal vivo con webcam
  python -m spectrum_live.run_server --source webcam --uri 0 --model yolov8s.pt
  ```
- [ ] Stampe pronte: **one-pager** e **bozza di lettera di interesse**.
- [ ] Se possibile: secondo schermo o proiettore.

---

## 1. Apertura — il problema (1–2 min)

> *"Buongiorno e grazie del tempo. Vi rubo dieci minuti. Parto da una domanda:
> quando i vostri operatori entrano in un edificio in fiamme, o in uno stabile
> da controllare, quante volte lo fanno **senza sapere dove sono le persone**?"*

Lascia rispondere. Poi:

> *"Oggi i droni esistono, ma le immagini le guarda un operatore a parte e non
> arrivano in modo utile a chi è dentro. Io ho costruito un sistema che prende
> gli occhi di un drone e li mette **direttamente nella mappa del comando e nel
> visore dell'operatore**, in tempo reale. Ve lo mostro adesso, dal vivo."*

---

## 2. Il concetto in una frase (30 sec)

> *"Tre pezzi: il **drone sono gli occhi**, questo **server è il cervello**, e la
> **vista** arriva sia alla sala comando sia al visore. Vi faccio vedere prima
> il cervello al lavoro."*

---

## 3. Demo dal vivo — la sala comando (3–4 min)

Avvia la sorgente (video scenario o webcam). Mostra **`localhost:8000/`**:

- *"Questa è la postazione di comando. Sulla mappa compaiono i puntini: ogni
  puntino è una persona o un oggetto rilevato dal drone, in tempo reale."*
- Indica l'elenco a destra: *"Qui ogni rilevamento ha un codice stabile, una
  confidenza e un livello di priorità — verde, giallo, rosso."*
- Indica il video con i riquadri: *"E qui il video del drone con le rilevazioni
  evidenziate."*

**Effetto "wow" con la webcam:** cammina davanti alla telecamera.

> *"Mi sto muovendo io adesso: vedete che compaio come 'persona' sulla mappa e
> mi traccia mentre mi sposto. Questo è dal vivo, non è un filmato registrato."*

---

## 4. Demo dal vivo — il visore (3–4 min)

Passa alla scheda **`localhost:8000/hud`**:

> *"Questo è quello che vedrebbe l'operatore nel visore. Le persone rilevate
> sono evidenziate, con distanza e direzione."*

Punto chiave (da spiegare con cura e onestà):

> *"Vedete questi contorni tratteggiati con la scritta 'muro'? Sono persone che
> l'operatore **non vede direttamente**, perché c'è un ostacolo in mezzo — ma il
> drone le ha viste dall'alto, quindi il visore gliele segnala lo stesso. È come
> dare all'operatore un senso in più: sapere dove sono le persone **prima** di
> arrivarci."*

Subito dopo, la frase di onestà (rafforza la credibilità):

> *"Voglio essere chiaro su un punto, perché conta: non è una radiografia che
> 'vede dentro i muri'. È una **sovrapposizione geolocalizzata**: il drone
> rileva, il sistema posiziona, il visore mostra. Con un sensore termico
> aggiungiamo il rilevamento attraverso fumo e vegetazione. Vi dico sempre
> esattamente cosa fa e cosa non fa."*

---

## 5. Stato del progetto (1 min) — ridurre il rischio percepito

> *"Quello che avete appena visto **funziona già**, gira su questo portatile. È
> un prototipo validato. Quello che manca è collegare il drone reale e i visori
> reali e provarlo sul campo con voi. È esattamente lì che mi serve il vostro
> aiuto."*

---

## 6. La richiesta (1–2 min) — chiara e a basso rischio

> *"Non vi chiedo soldi e non vi chiedo di comprare nulla oggi. Vi chiedo due
> cose, entrambe a costo zero per voi:"*

1. *"Una **sperimentazione gratuita** in uno scenario reale, quando vorrete."*
2. *"Una **lettera di interesse** dell'ente — vi lascio già la bozza pronta —
   che mi serve per accedere a bandi e finanziamenti e portare poi qui il
   sistema completo."*

> *"Per voi è un'opportunità senza rischio economico; per me è il passo che
> rende tutto reale."*

---

## 7. Chiusura e materiali (30 sec)

- Consegna **one-pager** + **bozza lettera di interesse**.
- *"Vi lascio una pagina di sintesi e una bozza di lettera già pronta: dovete
  solo adattarla sulla vostra carta intestata. Quando posso richiamarvi per
  fissare la sperimentazione?"*
- Concorda **una data di richiamo** prima di uscire (è il vero obiettivo: non
  finire con un "ci sentiamo").

---

## Domande difficili — risposte pronte

- **"Funziona davvero attraverso i muri?"**  
  *"No, e non lo dirò mai. Funziona perché il drone vede dall'alto e il visore
  ti riporta dove sono le persone. Il termico aggiunge fumo e vegetazione. È
  onesto e funziona."*

- **"Quanto costa?"**  
  *"Il software è pronto; il costo dipende dallo scenario e dal numero di
  postazioni. Definiamolo insieme dopo la sperimentazione, così paghereste su
  qualcosa che avete già visto funzionare."*

- **"Avete già un drone/visore?"**  
  *"Il sistema è progettato per droni standard e visori commerciali: si
  collegano via streaming standard. L'integrazione hardware è il passo che il
  finanziamento e la vostra sperimentazione rendono possibile."*

- **"E la privacy / la normativa?"**  
  *"Punto giusto. Il sistema è pensato per impieghi istituzionali e traccia ogni
  operazione. Su privacy, uso dei droni e appalti seguiamo la normativa vigente
  e lo definiamo nel protocollo di sperimentazione."*

- **"Quanto è affidabile il rilevamento?"**  
  *"Migliora con i dati del vostro scenario reale: la sperimentazione serve
  anche a questo. Oggi vi mostro la capacità; sul campo la calibriamo su di
  voi."*
