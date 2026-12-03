INSTRUCCIONES PARA CONFIGURAR EL ENTORNO EN WINDOWS

1. Abre una terminal (CMD o PowerShell) y navega hasta la carpeta de tu proyecto:
   cd ruta\a\tu\proyecto

2. Crea el entorno virtual (por ejemplo, llamado .venv):
   python -m venv .venv

3. Activa el entorno virtual:
   - En Command Prompt (CMD):
     .venv\Scripts\activate.bat

   - En PowerShell:
     .venv\Scripts\Activate.ps1

4. Verifica que el entorno este activo (veras (.venv) al inicio de la linea de comandos) e instala las dependencias desde requirements.txt:
   python -m pip install --upgrade pip
   pip install -r requirements.txt

5. Ejecuta tu script de analisis:
   python analize.py

6. Para salir del entorno virtual cuando termines:
   deactivate