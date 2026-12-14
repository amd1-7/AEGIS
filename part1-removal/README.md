# Aegis — Part 1 : Removal

Attaques sur le watermark TrustMark : effacement mesuré (bit accuracy, détection) vs qualité (PSNR, SSIM, LPIPS).

## Installation
```bash
cd part1-removal
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
Au premier lancement, TrustMark et LPIPS téléchargent leurs poids (connexion nécessaire).

## Structure
- `src/` : code réutilisable (métriques, TrustMark, attaques)
- `scripts/` : étapes à lancer dans l'ordre (00 → 03)
- `data/` : images (non commitées, régénérables)
- `results/` : CSV et figures
- `report/REPORT.md` : rapport

## Lancer
*(à compléter à chaque étape)*

## Reproductibilité
Seed fixée à 42 dans tous les scripts.
