# Cloudflare Pages + R2

本项目不需要服务器 GPU 或 TTS API：WebGPU/WASM 推理在浏览器内完成。Pages 提供静态应用及运行组件，R2 提供固定版本的原始权重及随附许可。权重、编译产物、电子书与访问凭据不要提交 GitHub。

## 构建和审核

1. 阅读 [NeuTTS Open License v1.1](../public/licenses/neutts/LICENSE) 和 [NOTICE](../public/licenses/NOTICE.md)；模型与派生运行时不属于 MIT。正式分发前请确认商业使用资格。
2. 使用 Node.js 20+；依照 README 运行 `npm run chrome:prepare`、`npm run chrome:threads`、`npm run frontend:build` 生成必要的运行时，准备 `model/` 中两份官方权重（可用 `NEUTTS_MODEL_DIR` 指定目录）。
3. `npm test`，`npm run cloudflare:prepare`。后者检查固定 SHA-256、GGUF 格式、文件大小与运行组件，生成 `dist/` 和 `build/cloudflare/r2/neutts-mini-1/<revision>/`。

## 首次部署

在本机通过 `npx wrangler login` 授权。以下命令仅创建新的资源；已存在时复用，勿覆盖其他项目。Wrangler 4.177+ 首次创建传统 Pages 项目需要 --force（跳过 Workers 自动委派）；后续部署不使用 --force。
```sh
npx wrangler r2 bucket create neureader-web-models
npx wrangler r2 bucket cors set neureader-web-models --file cloudflare/r2-cors.json
npx wrangler pages project create neureader-web --production-branch main --force
npx wrangler pages deploy dist --project-name neureader-web --branch main
```

通过 Cloudflare 控制台给 R2 绑定 `models.jackyra.com`，给 Pages 绑定 `reader.jackyra.com`（先检查 DNS 无冲突）。将 staging 目录下文件上传到同名 R2 key；模型使用 `application/octet-stream` 与 `public, max-age=31536000, immutable`，文本用正确 MIME。许可证与 manifest 需与权重一起发布。R2 CORS 只允许正式两个站点的匿名 GET/HEAD；其他预览地址和本地开发仍使用官方源。

```sh
revision=0d00c58515ae2063ef41a9781a64005a0bab6ed0
prefix=neutts-mini-1/$revision
npx wrangler r2 object put "neureader-web-models/$prefix/neutts-backbone-q8_0.gguf" --file "build/cloudflare/r2/$prefix/neutts-backbone-q8_0.gguf" --remote --content-type application/octet-stream --cache-control "public, max-age=31536000, immutable"
```

上传两份权重和所有 staged notices，不用 r2.dev 公共开发域名作为生产分发。完整部署后核验如下：
- Pages HTTPS、COOP/COEP，WebAssembly MIME 和 PWA 安装/离线行为；
- R2 GET/HEAD、CORS、每份模型字节数和 SHA-256；
- Chrome 新用户打开首页后自动下载并初始化模型，检查失败后手动重试、实际中文朗读和刷新后的缓存复用；分别检查 WebGPU 和 WASM 多线程。
- Cloudflare R2 有存储与请求计费；注意账号总用量和预算。R2 不执行模型推理。
