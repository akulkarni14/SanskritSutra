import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir:'./e2e', timeout:60000, fullyParallel:false, workers:1,
  use:{baseURL:'http://127.0.0.1:5173', headless:true, screenshot:'only-on-failure'},
  projects:[{name:'chromium',use:{browserName:'chromium'}}],
  webServer:[
    {command:'..\\..\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000',url:'http://127.0.0.1:8000/api/health',reuseExistingServer:true,timeout:60000,env:{CROSSLINGUAL_STORAGE:'storage'}},
    {command:'npm.cmd run dev',url:'http://127.0.0.1:5173',reuseExistingServer:true,timeout:60000}
  ]
});
