param(
    [string]$RunId = "e2e-live-v1",
    [string]$FromRetrieval = "",
    [switch]$VerifyAuthorsOpenAlex,
    [string]$AuthorRegistryPath = "",
    [string]$AmendmentsPath = "",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

Write-Host "=== [1/4] Checking .env configuration ===" -ForegroundColor Cyan
if (-not (Test-Path ".env") -and [string]::IsNullOrWhiteSpace($env:OPENAI_API_KEY)) {
    Write-Host "No .env file found and OPENAI_API_KEY is not set." -ForegroundColor Yellow
    Write-Host "Please create .env with OPENAI_BASE_URL, OPENAI_API_KEY, and OPENAI_MODEL." -ForegroundColor Yellow
    exit 1
}

if (-not $SkipTests) {
    Write-Host "=== [2/4] Running unit tests ===" -ForegroundColor Cyan
    python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) {
        throw "Unit tests failed (exit code $LASTEXITCODE)."
    }
}

$OutDir = Join-Path "runs" $RunId
if (Test-Path $OutDir) {
    throw "Output directory $OutDir already exists. Pass -RunId <new_name> to avoid overwriting."
}

Write-Host "=== [3/4] Running live E2E pipeline -> $OutDir ===" -ForegroundColor Cyan
$RunArgs = @("-m", "scholar_reference_agent", "run")

if (-not [string]::IsNullOrWhiteSpace($FromRetrieval)) {
    $RunArgs += @("--from-retrieval", $FromRetrieval)
} else {
    $RunArgs += @(
        "examples/survey.xiaobao-wu.json",
        "--seed-evidence", "examples/xiaobao-wu-seed-evidence.json"
    )
}

$RunArgs += @(
    "--live",
    "--raw-responses",
    "--output", $OutDir
)

if ($VerifyAuthorsOpenAlex) {
    $RunArgs += "--verify-authors-openalex"
}
if (-not [string]::IsNullOrWhiteSpace($AuthorRegistryPath)) {
    $RunArgs += @("--author-registry", $AuthorRegistryPath)
}

python @RunArgs
if ($LASTEXITCODE -ne 0) {
    throw "Live E2E run failed (exit code $LASTEXITCODE)."
}

Write-Host "=== [4/4] Running interface-v1.0 contract & secret validation ===" -ForegroundColor Cyan
python -m scholar_reference_agent validate-run $OutDir
if ($LASTEXITCODE -ne 0) {
    throw "validate-run failed (exit code $LASTEXITCODE)."
}

if (-not [string]::IsNullOrWhiteSpace($AmendmentsPath)) {
    if (-not (Test-Path $AmendmentsPath)) {
        throw "Amendments file not found: $AmendmentsPath"
    }
    $AmendedOutDir = "${OutDir}-with-amendments"
    Write-Host "=== [Extra] Generating amended report -> $AmendedOutDir ===" -ForegroundColor Cyan
    python -m scholar_reference_agent report --run-dir $OutDir --amendments $AmendmentsPath --output $AmendedOutDir
    if ($LASTEXITCODE -ne 0) {
        throw "Amended report generation failed (exit code $LASTEXITCODE)."
    }
    python -m scholar_reference_agent validate-run $AmendedOutDir
}

Write-Host "Done! Live archive saved at: $OutDir" -ForegroundColor Green
