\# Voice-Powered Memo Analyzer



A web application that records or accepts audio input, transcribes it using Azure AI Speech (Speech-to-Text), analyzes the transcript with Azure AI Language, and reads a synthesized summary back using Text-to-Speech. Built for CSC 391 Cloud Computing at Wake Forest University.



\## Architecture



Audio Input → Speech-to-Text (Azure AI Speech) → Text Analysis (Azure AI Language) → Text-to-Speech (Azure Neural TTS) → Results (UI + Audio) → Telemetry (App Insights)



\## Setup Instructions



\### Prerequisites

\- Python 3.9+

\- Azure for Students account

\- Azure CLI installed



\### 1. Provision Azure Resources



```bash

az group create --name csc391-speech-rg --location eastus2



az cognitiveservices account create --name csc391-speech --resource-group csc391-speech-rg --kind SpeechServices --sku F0 --location eastus2 --yes



az cognitiveservices account create --name csc391-language --resource-group csc391-speech-rg --kind TextAnalytics --sku F0 --location eastus2 --yes



az monitor log-analytics workspace create --resource-group csc391-speech-rg --workspace-name csc391-logs --location eastus2



az monitor app-insights component create --app csc391-insights --location eastus2 --resource-group csc391-speech-rg --workspace <WORKSPACE\_ID>

```



\### 2. Install Dependencies



```bash

python -m venv venv

venv\\Scripts\\Activate  # Windows

pip install -r requirements.txt

```



\### 3. Configure Environment



Copy `.env.example` to `.env` and fill in your Azure keys:

```bash

cp .env.example .env

```



\### 4. Run Locally



```bash

python app.py

```



Open http://localhost:5000



\### 5. Deploy to Azure App Service



```bash

az appservice plan create --name csc391-speech-plan --resource-group csc391-speech-rg --sku B1 --is-linux --location eastus2



az webapp create --resource-group csc391-speech-rg --plan csc391-speech-plan --name <YOUR\_APP\_NAME> --runtime "PYTHON:3.11"



az webapp config set --resource-group csc391-speech-rg --name <YOUR\_APP\_NAME> --startup-file "startup.sh"



az webapp config appsettings set --resource-group csc391-speech-rg --name <YOUR\_APP\_NAME> --settings AZURE\_SPEECH\_KEY="..." AZURE\_SPEECH\_REGION="eastus2" AZURE\_LANGUAGE\_KEY="..." AZURE\_LANGUAGE\_ENDPOINT="..." APPLICATIONINSIGHTS\_CONNECTION\_STRING="..."



az webapp deploy --resource-group csc391-speech-rg --name <YOUR\_APP\_NAME> --src-path deploy.zip --type zip

```



\## API Endpoints



\- `POST /transcribe` — Upload audio file, returns transcript with confidence scores

\- `POST /analyze` — Submit text, returns key phrases, entities, sentiment, linked entities

\- `POST /process` — Full pipeline: audio → transcript → analysis → TTS summary

\- `GET /telemetry-summary` — Returns session metrics and pipeline statistics



\## Cleanup



```bash

az group delete --name csc391-speech-rg --yes --no-wait

```

