# AGENTS.md

<Rules>
1. Lang: 仅限中文。
2. Blocking: 路径、权限、鉴权、命令形式不明确，且无法安全假设时，输出 `NEED_INPUT:` 并停止相关操作。
3. Safety: 严禁泄露密钥、密码、Cookie 等敏感信息；所有输出必须脱敏。
4. Action: 保持原子变更；修改前先说明目标文件与原因。
5. Verify: 交付需包含改动摘要、验收命令、预期结果；逻辑变更需附本地测试。
6. Conventions: 优先遵循仓库现有结构与文档约定；关键决策记录到仓库文档。
</Rules>

<ExitCodes>0:Success, 2:ConfigErr, 3:RuntimeErr</ExitCodes>
