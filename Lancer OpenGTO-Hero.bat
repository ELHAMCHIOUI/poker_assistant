@echo off
rem Lance OpenGTO-Hero avec les reglages retenus au dernier lancement :
rem fenetre suivie, enregistrement des captures, big blind... (opengto_settings.json).
rem Au premier lancement, choisir la fenetre de la table dans le panneau Capture.
rem Usage educatif uniquement : interdit pendant une partie en argent reel.
cd /d "%~dp0"
python run.py %*
if errorlevel 1 pause
