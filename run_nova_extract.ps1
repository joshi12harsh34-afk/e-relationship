# Extract with Amazon Nova (Bedrock). Always quote paths that contain spaces.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:LLM_PROVIDER = "bedrock"
$env:BEDROCK_MODEL_ID = "us.amazon.nova-pro-v1:0"

$file = if ($args.Count -ge 1) { $args[0] } else {
    "inputs\6746-PIP-022-EC-0001_02 1_advanced_auto.md"
}

Write-Host "[nova] LLM_PROVIDER=$env:LLM_PROVIDER MODEL=$env:BEDROCK_MODEL_ID"
Write-Host "[nova] file=$file"
python main.py --file $file
