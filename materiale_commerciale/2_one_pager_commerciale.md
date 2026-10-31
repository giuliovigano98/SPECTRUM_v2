# SPECTRUM Live
### Consapevolezza situazionale in tempo reale per soccorso e sicurezza

> **Documento commerciale — 1 pagina.** Sostituire `[...]` e i recapiti.
> Tono formale, claim onesti: presentare come *prototipo software validato*,
> non come prodotto finito né come "visione a raggi X" letterale.

---

**Il problema**  
Negli interventi in scenari complessi — incendi con fumo, ricerca di persone, controllo di edifici, gestione dell'ordine pubblico — gli operatori entrano spesso **senza sapere dove si trovino le persone**. Questo aumenta il rischio per i soccorritori e i tempi di intervento. Le immagini da drone esistono, ma oggi richiedono un operatore dedicato che le interpreti e non arrivano in modo utile a chi è sul campo.

**La soluzione**  
SPECTRUM Live trasforma il flusso video di un piccolo drone in **informazione operativa immediata**:

- **Gli occhi** — un drone (tipo DJI) invia il video al server via streaming standard (RTMP/RTSP).
- **Il cervello** — un server analizza il video in tempo reale, individua persone e oggetti, li localizza su mappa e assegna un livello di priorità/rischio.
- **La vista** — l'informazione arriva a due destinatari contemporaneamente:
  - una **postazione di comando** (stile "sala operativa"): mappa tattica, elenco delle persone/oggetti rilevati, allarmi;
  - dei **visori indossabili (head-up display)**: l'operatore vede evidenziate le persone rilevate, **anche quando sono nascoste alla sua vista diretta** (perché il drone le ha viste dall'alto), con distanza e direzione.

**Cosa è reale, con onestà tecnica**  
L'effetto "vedere oltre l'ostacolo" è una **sovrapposizione geolocalizzata in realtà aumentata**: il drone rileva la persona e il visore la mostra come segnaposto, anche se un muro è in mezzo. Un sensore **termico** opzionale aggiunge il rilevamento attraverso fumo e vegetazione leggera. *Non* è radiografia dei muri. Questa correttezza è un punto di forza commerciale: niente promesse che non si possono mantenere.

**Stato attuale (riduzione del rischio per chi investe)**  
- Prototipo software **funzionante e dimostrabile oggi**, su normale portatile, con video o webcam dal vivo (proof of concept validato in laboratorio).
- Architettura **pronta per il cloud/GPU** e per il collegamento di drone e visori reali.
- Mancano solo: integrazione dell'hardware (drone + visori) e la sperimentazione sul campo — obiettivo del finanziamento.

**Destinatari**  
Vigili del Fuoco, Protezione Civile, Forze dell'Ordine, sicurezza di siti critici e grandi eventi.

**Modello di ricavo (esempio)**  
- Vendita/licenza del sistema (server + software) per ente/comando.  
- Canone annuo di manutenzione e aggiornamenti.  
- Pacchetti hardware (drone + visori) e formazione.  
> Inserire numeri concreti: prezzo unitario `[€___]`, canone `[€___/anno]`, n. enti target `[__]`.

**Cosa chiediamo ora**  
Una **sperimentazione gratuita** in uno scenario reale e una **lettera di interesse/intenti** dell'ente, da utilizzare per accedere a finanziamenti e bandi.

---

**[Nome Azienda]** · [Nome Cognome], [ruolo] · [telefono] · [email/PEC] · [sito]
