# Подготовка окружения

[![Лекция 04 vol 1: Организация кода в ML проектах](http://img.youtube.com/vi/yFGYz8XAw30/0.jpg)](http://www.youtube.com/watch?v=yFGYz8XAw30 "Лекция 04 vol 1: Организация кода в ML проектах")

Start by [installing uv](https://docs.astral.sh/uv/getting-started/installation/)

How to code using agents: [learn cursor](https://cursor.com/learn)

## Creating python environment

```shell
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Old way: pyenv

Install deps

```bash
brew install openssl xz gdbm
```

Install python versions

```shell
pyenv install 3.12 && \
pyenv virtualenv 3.12 mlproducts-env && \
source ~/.pyenv/versions/mlproducts-env/bin/activate
```

Install requirements

```shell
python3 -m pip install -r requirements.txt
```

### VS Code configuration

Set up `.vscode/settings.json`:

```json
{
    "python.envFile": "${workspaceFolder}/.env",
    "terminal.integrated.env.osx": {
        "PYTHONPATH": "${workspaceFolder}/src"
    },
    "python.analysis.extraPaths": [
        "${workspaceFolder}/src"
    ],
    "editor.formatOnSave": true
}
```

### Run Jupyter

```shell
make run-jupyter
```

or use direct command

```shell
jupyter notebook jupyter_notebooks --ip 0.0.0.0 --port 8899 \
	--NotebookApp.token='' --NotebookApp.password='' --allow-root --no-browser
```

## Data preparation

### Датасеты и артефакты

В корне репозитория используются два каталога:

| Каталог | Содержимое | Как получить |
|---|---|---|
| `course_datasets/` | Входные датасеты, включая вложенные каталоги `artworks/` и `recsys_hf_dataset_v2/` | Скачать через Git LFS |
| `memes/` | Изображения мемов для занятия по эмбеддингам изображений; отдельный необязательный датасет | Скачать отдельно через Git LFS |
| `data/` | Обученные модели, кеши, логи и результаты запусков | Создаются при выполнении практикумов |

По умолчанию код читает датасеты из `course_datasets/`, а артефакты сохраняет в `data/`. Переопределить пути можно переменными `COURSE_DATASETS_DIR` и `DATA_DIR`; для изображений мемов используется `MEMES_DATASET_DIR` (по умолчанию `memes/` в корне репозитория). Сжатые `.csv.gz` и `.jsonl.gz` распаковывать не нужно: код читает их напрямую.

Git LFS хранит в Git небольшие файлы-указатели, а содержимое датасетов — отдельно на LFS-сервере. **Инструкция ниже заработает после публикации автором коммита с датасетами и соответствующих LFS-объектов.** ZIP-архив репозитория может содержать только указатели: используйте команды ниже для получения самих данных.

### Скачать датасеты через Git LFS

Установите Git и [Git LFS](https://git-lfs.com/). Например, на macOS:

```bash
brew install git-lfs
```

На Ubuntu / Debian:

```bash
sudo apt-get update
sudo apt-get install git-lfs
```

При первом скачивании клонируйте репозиторий, затем загрузите датасеты. `GIT_LFS_SKIP_SMUDGE=1` откладывает скачивание больших файлов до явной команды `git lfs pull`:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/aleksandr-dzhumurat/ai_product_engineer.git
cd ai_product_engineer
git lfs install --local
git lfs pull --include="course_datasets/**" --exclude=""
```

Если репозиторий уже есть, выполните из его корня:

```bash
git lfs install --local
GIT_LFS_SKIP_SMUDGE=1 git pull --ff-only
git lfs pull --include="course_datasets/**" --exclude=""
```

Проверьте загрузку:

```bash
git lfs ls-files
git lfs fsck
gzip -t course_datasets/Health_and_Personal_Care.jsonl.gz
```

Если вместо CSV или архива вы видите текст, начинающийся с `version https://git-lfs.github.com/spec/v1`, это LFS-указатель. Выполните `git lfs pull` из корня репозитория. Ошибка `object does not exist` означает, что соответствующий LFS-объект ещё не опубликован; ошибка квоты требует проверки LFS-хранилища владельцем репозитория.

Для отдельного занятия можно скачать только нужные файлы. Например, для e-commerce-практикумов:

```bash
git lfs pull --include="course_datasets/Health_and_Personal_Care.jsonl.gz,course_datasets/meta_Health_and_Personal_Care.jsonl.gz" --exclude=""
```

Для занятия `vol_04_deep_dive_12_image_embeddings.ipynb` отдельно скачайте изображения мемов (около 416 МиБ). В основной набор `course_datasets/` они не входят:

```bash
git lfs pull --include="memes/**" --exclude=""
```

Остальные занятия не требуют скачивания `memes/`. При обычном клонировании с активным LFS-фильтром Git может скачать все LFS-объекты сразу; используйте показанный выше `GIT_LFS_SKIP_SMUDGE=1`, чтобы выбирать наборы отдельно. В Docker Jupyter каталог доступен как `/opt/ml/memes`; если контейнер уже работал до изменения конфигурации, пересоздайте его:

```bash
docker compose up -d --no-deps --force-recreate jupyter
```

### Автору курса: опубликовать датасеты

Правила `course_datasets/**` и `memes/**` уже заданы в `.gitattributes`, а каталог разрешён в `.gitignore`. После установки Git LFS выполните из корня репозитория:

```bash
git lfs install --local
git add .gitattributes .gitignore
git add course_datasets/ memes/
git add --renormalize course_datasets/ memes/
git lfs status
git lfs ls-files
git diff --cached --stat
```

`--renormalize` применяет LFS-фильтр к уже отслеживаемым файлам в этих каталогах; историю прошлых коммитов эта команда не переписывает. Проверьте состав подготовленного коммита, затем опубликуйте его:

```bash
git commit -m "Store course datasets in Git LFS"
git push origin HEAD
```

Настроенный командой `git lfs install` hook загружает LFS-объекты при обычном `git push`. Если загрузка прервалась, повторите её и отправку коммита:

```bash
git lfs push origin HEAD
git push origin HEAD
```

Датасеты необходимо опубликовать до того, как студенты начнут выполнять инструкцию скачивания. О хранении и передаче данных: [GitHub LFS billing](https://docs.github.com/en/billing/concepts/product-billing/git-lfs). Настройка и публикация описаны в [инструкции GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage).

### Google Colab: альтернативная загрузка через Google Drive

For Google Colab, go to [Google Drive](https://drive.google.com/drive/my-drive) and create a directory called `ai_product_engineer_course`.

![Создание каталога курса в Google Drive](img/collab_dir_creation.png)

Step 1: download the data to your local machine, or copy it to our Google Drive: [ML for products](https://drive.google.com/drive/folders/1FMLKfNZZyFgzOhWjOiyeN3XvCsjT5-ET?usp=drive_link)

![Датасеты курса в Google Drive](img/datasets.png)

Upload `jupyter_notebooks` from your local machine to Google Drive. This is optional — you can also run all the Jupyter code locally.

![Каталог с учебными ноутбуками](img/jupyter_notebooks_dir.png)

Also upload the `src` directory to Google Drive.

Open the first notebook [vol_00_pre_requirements_01_machine_learning_intro.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_01_machine_learning_intro.ipynb) and enjoy!

## Local option

[Docker Desktop для Windows](https://docs.docker.com/desktop/setup/install/windows-install/)

Подробнее про [WSL](https://learn.microsoft.com/en-us/windows/wsl/install).

## Remote option

### Connect to a remote server

edit `~/.ssh/config`

```sshconfig
Host remote_dev
    HostName 168.119.168.170
    User root
    Port 22
    IdentityFile ~/.ssh/id_rsa
```

Connect in VSCode

- Click the green icon in the bottom-left corner
- Select "Connect to Host..."
- Choose "remote_dev" from the list

Install [SFTP extension](https://marketplace.visualstudio.com/items?itemName=Natizyskunk.sftp)

### Dev Container configuration

Install [Dev Containers](https://code.visualstudio.com/docs/devcontainers/create-dev-container).

Configure with `.devcontainer/devcontainer.json`

```json
{
    "image": "python:3.13",
    "runArgs": [
        "--network=host"
    ],
    "customizations": {
        "vscode": {
            "extensions": [
                "ms-python.python",
                "ms-python.vscode-pylance"
            ],
            "settings": {
                "python.defaultInterpreterPath": "/usr/local/bin/python"
            }
        }
    }
}
```

The image and interpreter path refer to the [official Python image](https://hub.docker.com/_/python). Install the project dependencies inside the container as well.

To search for extensions, press `Ctrl`+`Shift`+`P`

[Cloud.ru](https://cloud.ru/) — возможность удалённо подключиться к Ubuntu и настроить Docker.

Интересная ссылка: [Google Colab remote](https://www.linkedin.com/posts/jeremy-arancio_struggling-with-running-llms-for-your-experimentations-activity-7376201218483863552-XIQw)

[Add ssh key to remote machine](https://community.hetzner.com/tutorials/add-ssh-key-to-your-hetzner-cloud)

## Keys generation

key generation

```shell
ssh-keygen -o  -t ed25519 -f ~/.ssh/meaningful_key_name -C "your_terminal_name"
```

Access restrictions

```shell
chmod 600 ~/.ssh/meaningful_key_name
```

Downloading repo if restricted

```shell
GIT_SSH_COMMAND="ssh -i ~/.ssh/meaningful_key_name" git clone ssh://git@gitlab.com/ORG/repo.git
```

OR modify ssh config `nano ~/.ssh/config`

```sshconfig
Host gitlab.YOURCOMPANY.com
    HostName gitlab.YOURCOMPANY.com
    User git
    IdentityFile ~/.ssh/your_key_name
    IdentitiesOnly yes

Host github-personal
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
```

## VSCode settings

Дополнительные материалы по Git, редактору и организации кода:

- [GitHub's git cheatsheet](https://education.github.com/git-cheat-sheet-education.pdf)
- [GitLab's git cheatsheet](https://about.gitlab.com/images/press/git-cheat-sheet.pdf)
- [Learn Git Branching](https://learngitbranching.js.org/)
- [14-vs-code-extensions-every-data-engineer-should-swear-by-for-maximum-productivity](https://medium.com/@manojkumar.vadivel/14-vs-code-extensions-every-data-engineer-should-swear-by-for-maximum-productivity-9fcc2e1b3c4f)
- [clickhouse-support](https://marketplace.visualstudio.com/items?itemName=LinJun.clickhouse-support)
- [python-software-development-course](https://github.com/phitoduck/python-software-development-course)
- [clean-code-python](https://testdriven.io/blog/clean-code-python/)
- [refactoring](https://martinfowler.com/books/refactoring.html)
- [ohmyzsh](https://github.com/ohmyzsh/ohmyzsh/wiki/Installing-ZSH)
- [zsh-autosuggestions](https://github.com/zsh-users/zsh-autosuggestions/blob/master/INSTALL.md#oh-my-zsh)
- [zsh-syntax-highlighting](https://github.com/zsh-users/zsh-syntax-highlighting/blob/master/INSTALL.md)
- [ohmyz.sh](https://ohmyz.sh/#install)
- [Taking Python to Production: A Professional Onboarding Guide](https://www.notion.so/Taking-Python-to-Production-A-Professional-Onboarding-Guide-799409731bf14c78a531ac779f1bd76d?pvs=21)
- [keyboard-shortcuts-macos](https://code.visualstudio.com/shortcuts/keyboard-shortcuts-macos.pdf)
- [keyboard-shortcuts-linux](https://code.visualstudio.com/shortcuts/keyboard-shortcuts-linux.pdf)

## Bonus: setting up remote server for multiple users

Пример: SSH и управление пользователями на Alibaba Cloud (Ubuntu).

### 1. Add SSH Public Key to Remote Machine

Three methods to allow key-based login:

- **`ssh-copy-id`** (easiest): `ssh-copy-id -i ~/.ssh/id_rsa.pub user@server-ip`
- **Manual**: Append key to `~/.ssh/authorized_keys`, set permissions `chmod 600`
- **One-liner pipe**: `cat ~/.ssh/id_rsa.pub | ssh user@server-ip "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"`

Key permissions: `~/.ssh` must be `700`, `authorized_keys` must be `600`.

---

### 2. Create User `trova` with Password Login

```bash
sudo adduser trova          # creates user + home dir, prompts for password
```

Enable password authentication in `/etc/ssh/sshd_config`:

```sshconfig
PasswordAuthentication yes
PermitEmptyPasswords no
```

Restart SSH:

```bash
sudo systemctl restart sshd
```

Connect from local:

```bash
ssh trova@your-server-ip
```

Optional — grant sudo: `sudo usermod -aG sudo trova`

---

### 3. Remove User or Disable Login

| Goal | Command |
|---|---|
| Delete user + home dir | `sudo userdel -r trova` |
| Lock account | `sudo usermod -L trova` |
| Block shell access | `sudo usermod -s /sbin/nologin trova` |
| Expire account immediately | `sudo usermod --expiredate 1 trova` |
| Remove SSH keys | `sudo rm /home/trova/.ssh/authorized_keys` |
| Kill active session | `sudo pkill -u trova` |

Verify user is gone: `id trova`
