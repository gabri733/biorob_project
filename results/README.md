# Risultati degli sweep

Qui ci sono solo tabelle, grafici e report. Le cartelle delle singole simulazioni (`runs/`, circa 2,5 GB
di file xdmf/h5) restano in locale: si rigenerano con gli script.

| Cartella | Script | Contenuto |
|---|---|---|
| `field_sweep/<direzioni>/` | `scripts/sweep_fields.py` | H, t, Ba, Br con `bistable_shell.py` non modificato (mesh 0.4, 1 strato, 20 passi). Partire da `REPORT.md` |
| `field_sweep/ranking.csv` | `scripts/combine_sweeps.py` | campo di instabilità e tenuta di ogni guscio |
| `direction_scan/` | `scripts/scan_directions.py` | effetto della direzione di Br su due gusci |
| `sweep/` | `scripts/sweep_shell.py` | modello assialsimmetrico veloce: bistabilità e pressione che fa scattare il guscio |

Il nome `Ba-x_Br+x` significa: Ba lungo -x, Br lungo +x.

## Cosa si vede

- Il guscio di default (H=0.5, t=0.25) non è bistabile: torna sempre alla forma iniziale.
- Con Br uniforme il guscio si inverte se Ba è **opposto** a Br. Con campi paralleli si appiattisce soltanto,
  con campi perpendicolari si inclina e poi torna indietro.
- Conta solo il prodotto Ba x Br: con metà Br serve il doppio di Ba.
- A parità di campo, i gusci più alti (H=1.2, il massimo provato qui) tengono meglio la forma invertita.
- Verificato con un solutore 3D smorzato (mesh 0.5, Br = 0.1 T, campi opposti lungo x): H=1.2, t=0.15 scatta tra
  0.18 e 0.24 T; H=1.0, t=0.15 tra 0.17 e 0.22 T. Entrambi restano invertiti a campo spento.

## Limiti

- **I campi di scatto sono provvisori: dipendono dalla mesh.** Per H=1.2, t=0.15 `bistable_shell.py` con mesh 0.3
  e 2 strati arriva a 0.28 T senza scattare. Il confronto con lo smorzamento su mesh più fine è in corso.
- `stopped` nelle tabelle indica che il solutore si è fermato, probabilmente per instabilità: non prova lo scatto.
- `sweep/` usa Br **radiale**: con Br uniforme i suoi valori `B_on` e `B_off` non valgono.
  Restano validi bistabilità, `p_on` e `p_off`, che non dipendono da Br.
- Il ritorno alla forma iniziale con il campo non è ancora stato studiato per Br uniforme.
