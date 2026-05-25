# Subber

## 项目概览

Subber 是一个多语种视频听译生成中文字幕的 CLI 工具。

目录：/Users/lidan/Src/Subber

主要流程：视频 → 提取 WAV → 远程 Whisper 听译 → 远程翻译模型 → 中文字幕。

入口：`subber` 命令（Python entry point），或 `./whisper_ja_vad.sh`。

## 重要文件

- subber/cli.py：CLI 编排器，负责流程控制、服务健康检查、UI
- subber/config.py：YAML 配置加载，环境变量覆盖
- subber/remote_whisper_client.py：HTTP 客户端，上传 WAV，轮询进度
- whisper_remote_service.py：远端 Whisper HTTP 服务
- transcribe_srt_chunked.py：whisper-cli 封装，整段 VAD 听译
- translate_srt_ja_to_zh.py：调用 OpenAI API 翻译 SRT
- deploy_windows.py：远程 Windows 部署脚本
- deploy_macos.py：远程 macOS 部署脚本
- config.yaml：配置文件

## 远程服务

默认通过 HTTP 直连远端服务：
- 听译：http://{host}:8082
- 翻译：http://{host}:8081/v1

部署脚本负责在远端安装所有依赖、下载模型、配置自启动。

## 开发注意事项

- macOS 文件系统大小写不敏感，注意 Subber/subber 目录命名
- 远端 Windows 使用 PowerShell，SSH 命令注意编码
- 部署脚本和 CLI 职责分离，CLI 不做部署
