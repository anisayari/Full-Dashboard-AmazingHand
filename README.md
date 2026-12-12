# Full-Dashboard-AmazingHand

Dashboard autonome pour **Amazing Hand**. C'est le point d'entrée si tu veux brancher la main, la configurer, la calibrer, piloter les moteurs, faire de la téléop caméra et tester des modèles IA sans te battre avec plusieurs outils séparés.

## 🚀 Démarrage rapide

```bash
cd Full-Dashboard-AmazingHand
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd web
npm install
cd ..
python scripts/start_web_stack.py
```

Une fois lancé :

- 🌐 API locale : `http://127.0.0.1:8765`
- 🖥️ Dashboard web : `http://127.0.0.1:5173`

Le script de démarrage vérifie l'environnement Python, les dépendances Node et l'outillage ESP32 si tu veux flasher depuis l'interface.

## 🧭 Ce que tu trouves dans le projet

- 💻 `web/` : frontend React + Vite
- ⚙️ `api/` : API FastAPI locale
- 🔩 `mysetup/` : logique de contrôle, routage, audit et logs
- 🧪 `scripts/` : commandes utilitaires et helpers de lancement
- 🧷 `config/` : configuration par défaut et surcharge locale
- 🗂️ `data/` : datasets enregistrés
- 🧠 `models/` : modèles entraînés et artefacts
- 📡 `esp32/` : bridge ESP32 / Waveshare

## 🕹️ Les grands modes du dashboard

- 🔌 `Setup` : connexion, détection des ports, IDs, actions de base
- 🎯 `Calibration` : médianes, directions moteur, couple, sécurité
- ✋ `3D Control` : vue Three.js, contrôle moteur, téléop et pair mode
- 🧠 `IA Training` : dataset, entraînement, chargement et inférence
- 🔎 `Diagnostics` : audit matériel, monitoring, rapports

## Sauvegarde des poses d’entraînement

Le panneau **Data Collection** relit le fichier local avant d’autoriser une importation ou une capture. Si la lecture échoue, conservez une copie du fichier avant de le réparer puis utilisez **Retry Load**. Le serveur refuse de remplacer un fichier illisible. Un import valide remplace les échantillons des deux mains après confirmation. Lors d’une reprise guidée, les anciennes prises de la pose restent disponibles jusqu’à la première nouvelle capture.

- **Retry Save** réessaie l’écriture de l’état courant après une panne. Attendez la confirmation avant de fermer la page.
- En cas de conflit entre onglets, utilisez **Export Dataset** pour conserver vos modifications locales avant **Reload Dataset**. Le rechargement abandonne la copie locale. Les changements ne sont pas fusionnés automatiquement.
- La caméra de collecte s’arrête en quittant ce panneau. **Cancel Camera** annule aussi une demande d’accès en attente.

L’API locale `GET /api/ml/dataset` renvoie une révision du fichier. Incluez-la dans le champ `base_revision` de la requête POST avec la liste `samples` pour détecter les modifications concurrentes. Si la révision diffère, `stale_ignored` vaut `true` et le fichier est conservé. Sans révision, le serveur conserve le contrôle historique des dates. Lancez une seule instance du serveur pour ce répertoire de données.

## 📷 Téléop MediaPipe

La téléop caméra peut tourner en deux modes :

- `Mapping` : la main détectée pilote directement les targets
- `Inference IA` : les features caméra passent dans les modèles sélectionnés

Quelques points utiles :

- ✅ le changement de mode fonctionne maintenant en live, sans redémarrer la caméra
- ✅ le changement de modèle pris en compte après `Start Camera` fonctionne aussi
- ✅ la trace MLP peut être activée ou coupée à la demande
- ⚡ quand la trace est coupée, le backend n'envoie plus les détails des couches
- ⚡ quand la trace est activée, elle est rafraîchie moins souvent que la prédiction pour garder une UI plus réactive

Si tu veux la meilleure fluidité, laisse la trace désactivée et active-la uniquement quand tu veux inspecter un modèle.

## 🛠️ Commandes utiles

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

# Interface Tk de secours
python scripts/setup_gui.py
```

## ⚙️ Configuration

Fichiers principaux :

- `config/default_config.json` : base versionnée
- `config/user_config.json` : surcharge locale non versionnée

Valeurs réseau par défaut :

- SSID : `AmazingHand-Setup`
- Password : `change-me`
- TCP Port : `7777`
- Host/IP : `esp32.local`

Change-les avant de flasher un ESP32 sur un vrai réseau.

## 🧱 Compatibilité

Le dossier s'appelle `Full-Dashboard-AmazingHand`, mais le package Python et plusieurs variables gardent le préfixe `MYSETUP_*`. C'est volontaire, pour éviter de casser les scripts et les automatisations déjà en place.

Variables fréquentes :

- `MYSETUP_LOGS_ENABLED=true|false`
- `MYSETUP_LOG_ROOT=/chemin/vers/un/dossier`
- `MYSETUP_DEBUG_LOGS=true|false`
- `ARDUINO_TRANSPORT=serial|tcp`
- `ARDUINO_TCP_HOST=127.0.0.1`
- `ARDUINO_TCP_PORT=7777`

## 🔗 Référence

La base mécanique, la documentation d'assemblage et les ressources d'origine viennent du projet source :
[Amazing Hand original project](https://github.com/pollen-robotics/AmazingHand)

## Vérifier la sécurité sans brancher de moteur

Les commandes de mouvement refusent les angles non finis (`NaN`, infini) avant tout envoi de vitesse ou de position. Chaque main utilise huit identifiants distincts compris entre 1 et 253. Le test séquentiel valide les poses d’ouverture et de fermeture avant d’activer le couple. Les commandes finies conservent les limites d’angle du matériel.

Les mises à jour de la calibration et des paramètres de sécurité passent par un fichier temporaire. Si une valeur est invalide ou si la sauvegarde échoue, les réglages précédents sont conservés.

```bash
python -m unittest discover -s tests -p test_motion_safety.py
```

Cette série utilise des contrôleurs simulés. Pour exécuter également les tests de l’API après installation des dépendances Python, utilisez `python -m unittest discover -s tests`.
