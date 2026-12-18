$ErrorActionPreference = "Stop"

python -m pip install --upgrade pip
python -m pip install -r .\requirements.txt
python -m unittest -v test_main.py

python -m PyInstaller `
    --noconsole `
    --name OCR-Typing-Assistant `
    --add-data "assets;assets" `
    --add-data "screenshots;screenshots" `
    main.py
