# Full-Dashboard-AmazingHand

Ce dossier contient le dashboard autonome pour **Amazing Hand**. Si ton but est de lancer l'outil, brancher la main, calibrer, piloter et tester l'IA, c'est ici qu'il faut commencer.

## Ce qu'il y a dedans

- 💻 `web/` : interface React + Vite
- ⚙️ `api/` : backend FastAPI local
- 🔩 `mysetup/` : logique Python pour le contrôle, le routage, l'audit et les logs
- 🧪 `scripts/` : lancement, tests manuels et outils utilitaires
- 🧷 `config/` : config par défaut et config locale
- 🗂️ `data/` : datasets sauvegardés
- 🧠 `models/` : modèles entraînés et artefacts
- 📡 `esp32/` : firmware bridge ESP32 / Waveshare

## Installation

```bash
cd Full-Dashboard-AmazingHand
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd web
npm install
cd ..
```

## Lancement conseillé

```bash
python scripts/start_web_stack.py
```

Par défaut :

- 🌐 API Python : `http://127.0.0.1:8765`
- 🖥️ UI web : `http://127.0.0.1:5173`

Le script de démarrage vérifie les dépendances Python et Node. Il contrôle aussi `arduino-cli` et le core ESP32 si tu veux flasher le firmware depuis le dashboard.

## Les modes principaux

- 🔌 `Setup` : connexion, détection des ports, attribution des IDs, actions de base
- 🎯 `Calibration` : positions médianes, directions moteur, couple et sécurité
- ✋ `3D Control` : vue Three.js, contrôle doigt par doigt, mode pair et téléop MediaPipe
- 🧠 `IA Training` : dataset, entraînement, chargement de modèles et inférence
- 🔎 `Diagnostics` : monitoring live, audit matériel, rapports et aide au câblage

## Téléop MediaPipe

Le mode téléop peut tourner en mapping direct ou en inférence IA.

- `Trace MLP live` est maintenant optionnelle
- quand elle est coupée, le backend n'envoie plus la trace détaillée
- quand elle est activée, elle se rafraîchit moins souvent que les prédictions pour garder une UI plus fluide

En pratique, si tu veux la meilleure réactivité, laisse la trace désactivée et active-la seulement pour inspecter un modèle.

## Scripts utiles

```bash
# API seule
uvicorn api.app:app --host 127.0.0.1 --port 8765

# Frontend seul
cd web
npm run dev

# Test séquentiel droite puis gauche
cd ..
python scripts/test_hands.py --port /dev/tty.usbmodemXXXX

# Audit matériel
python scripts/run_audit.py --port /dev/tty.usbmodemXXXX --scans 3

# Assistant terminal
python scripts/setup_interactive.py

# Fallback Tk
python scripts/setup_gui.py
```

## Configuration

- `config/default_config.json` : config par défaut
- `config/user_config.json` : config locale non versionnée

Les identifiants Wi-Fi par défaut sont volontairement neutres :

- SSID : `AmazingHand-Setup`
- Password : `change-me`
- TCP Port : `7777`
- Host/IP : `esp32.local`

Pense à les changer avant de flasher un ESP32 sur ton réseau.

## Compatibilité

Le dossier s'appelle `Full-Dashboard-AmazingHand`, mais les variables `MYSETUP_*` et le package Python `mysetup` restent en place pour éviter de casser les scripts existants.

Variables courantes :

- `MYSETUP_LOGS_ENABLED=true|false`
- `MYSETUP_LOG_ROOT=/chemin/vers/un/dossier`
- `MYSETUP_DEBUG_LOGS=true|false`
- `ARDUINO_TRANSPORT=serial|tcp`
- `ARDUINO_TCP_HOST=127.0.0.1`
- `ARDUINO_TCP_PORT=7777`

## Référence

Si tu veux retrouver la base mécanique, la doc d'assemblage ou les autres ressources d'origine, elles viennent du dépôt source :
[Amazing Hand original project](https://github.com/pollen-robotics/AmazingHand)
