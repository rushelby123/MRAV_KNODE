# Note di lavoro

## Modo di lavorare

- Ricavato da librerie Python precedenti dell'autore: `src/<pacchetto>`, `tests/`, `docs/`, `examples/`,
  `pyproject.toml` con setuptools ed extra `dev`, `CHANGELOG.md`, licenza Apache-2.0.
- Commit descrittivi in inglese, lavoro su branch e merge verso `main`.
- Scelte non ricavate da lì: `uv` con lockfile, `ruff`, GitHub Actions.

## Cosa si riusa dal codice del paper (`paper/`)

- Si riusano: la struttura della dinamica (`MRAV_known_dynamics`), i due rami separati per traslazione
  e rotazione (`KNODE.forward`), RK4 con ingresso costante nel passo, la loss a più passi (`L_theta`).
- Non si riusa il codice: ha parametri globali di modulo, un ciclo Python per ogni campione e parti
  specifiche di Windows (`ctypes.windll`). La versione nuova lavora a batch e gira su CPU.
- `paper/` contiene il codice originale spostato senza modifiche.

## Dove paper e codice pubblicato non coincidono

| Voce | Paper | Codice |
|---|---|---|
| Rete | 1 strato, 64 ReLU, per ramo | 3 strati, 32-128-16, per ramo |
| Learning rate | 0.001 | 0.01 |
| Orizzonti | 1, 25, 50 | 1, poi 10 |
| Loss | errore di previsione a più passi (eq. 21) | lo stesso più un termine di dinamica inversa |
| Residuo | sommato all'accelerazione | moltiplicato per `M^-1` e ruotato |
| Dati | 9 voli da 20 s | 11 dataset, 10 s secondo il loro README |

Qui si parte dalle scelte del paper.

## Scelte da rivedere con Gabriele

- **Loss.** L'integrale dell'eq. 21 contiene una delta di Dirac nei tempi di campionamento: si riduce alla
  media dei quadrati degli errori sui campioni dell'orizzonte. È la forma implementata.
- **Rami separati** per traslazione e rotazione: opzionali nella libreria.
- **Nome**: `knode` è provvisorio.
- **Repo**: la libreria vive in `MRAV_KNODE` su un branch, il codice del paper è in `paper/`.

## Simulatori

- Con tutti gli effetti spenti il drone reale mantiene la spinta quadratica nel comando: l'errore di
  linearizzazione del modello puro resta, ed è zero solo in hovering.
- I parametri (1 kg, 4 celle, 1.5 Ah) sono plausibili ma non identificati su un drone vero.
- Il comando nel log è quello chiesto dal controllore, prima della saturazione.
