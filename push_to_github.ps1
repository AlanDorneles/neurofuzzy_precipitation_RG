# Script para enviar projeto ao GitHub
# Salve como: push_to_github.ps1
# Execute como: .\push_to_github.ps1

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  ENVIANDO PROJETO NEUROFUZZY AO GITHUB" -ForegroundColor Cyan
Write-Host "================================================`n" -ForegroundColor Cyan

# 1. Pedir informações do usuário
$username = Read-Host "Digite seu username do GitHub"
$reponame = "neurofuzzy_precipitation_RG"

Write-Host "`n[INFO] Configuração:" -ForegroundColor Yellow
Write-Host "  Username: $username"
Write-Host "  Repositório: $reponame"
Write-Host "  URL: https://github.com/$username/$reponame.git`n"

$confirm = Read-Host "Essas informações estão corretas? (s/n)"
if ($confirm -ne "s") {
    Write-Host "Operação cancelada." -ForegroundColor Red
    exit
}

# 2. Mudar para diretório do projeto
$projectPath = "C:\Users\aland\OneDrive\Área de Trabalho\Neurofuzzy"
Set-Location $projectPath
Write-Host "[1] Entrando no diretório do projeto..." -ForegroundColor Green
Write-Host "    Diretório: $projectPath`n"

# 3. Verificar se git já está inicializado
if (!(Test-Path ".git")) {
    Write-Host "[2] Inicializando repositório git..." -ForegroundColor Green
    git init
} else {
    Write-Host "[2] Repositório git já existe!" -ForegroundColor Green
}

# 4. Adicionar remote
Write-Host "`n[3] Adicionando remote origin..." -ForegroundColor Green
$remoteUrl = "https://github.com/$username/$reponame.git"

# Remover remote se já existir
git remote remove origin 2>$null
git remote add origin $remoteUrl
Write-Host "    Remote adicionado: $remoteUrl`n"

# 5. Renomear branch para main
Write-Host "[4] Preparando branch..." -ForegroundColor Green
$currentBranch = git rev-parse --abbrev-ref HEAD
if ($currentBranch -eq "master") {
    git branch -M main
    Write-Host "    Branch renomeado: master → main`n"
} else {
    Write-Host "    Branch já é: $currentBranch`n"
}

# 6. Status do repositório
Write-Host "[5] Status do repositório:" -ForegroundColor Green
git status
Write-Host ""

# 7. Fazer push
Write-Host "[6] Fazendo push para GitHub..." -ForegroundColor Green
Write-Host "    Isso pode pedir autenticação...$n"

$retry = $true
$attempts = 0
$maxAttempts = 3

while ($retry -and $attempts -lt $maxAttempts) {
    $attempts++
    
    try {
        git push -u origin main
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "`n================================================" -ForegroundColor Green
            Write-Host "  ✓ SUCESSO! Projeto enviado ao GitHub!" -ForegroundColor Green
            Write-Host "================================================" -ForegroundColor Green
            Write-Host "  URL: https://github.com/$username/$reponame" -ForegroundColor Cyan
            Write-Host "================================================" -ForegroundColor Green
            $retry = $false
        } else {
            if ($attempts -lt $maxAttempts) {
                Write-Host "`n❌ Erro no push. Tentando novamente..." -ForegroundColor Yellow
            }
        }
    }
    catch {
        Write-Host "❌ Erro: $_" -ForegroundColor Red
        if ($attempts -lt $maxAttempts) {
            Write-Host "Tentando novamente..." -ForegroundColor Yellow
        }
    }
}

if ($attempts -ge $maxAttempts) {
    Write-Host "`n❌ Falha após $maxAttempts tentativas." -ForegroundColor Red
    Write-Host "`nSugestões:" -ForegroundColor Yellow
    Write-Host "1. Verifique se o repositório já existe no GitHub"
    Write-Host "2. Verificar autenticação: https://docs.github.com/pt/authentication"
    Write-Host "3. Use token em vez de senha"
    Write-Host "4. Verificar permissões do seu token GitHub"
}

Write-Host "`nPressione Enter para sair..."
Read-Host
