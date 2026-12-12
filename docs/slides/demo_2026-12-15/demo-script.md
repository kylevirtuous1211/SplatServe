# 2026-12-15 Demo 腳本

整場約 10 分鐘：先講 4 張投影片，現場示範使用者頁和三個模型，再講 2 張投影片，現場示範 SplatVisor，最後 3 張投影片。
投影片是同一個資料夾的 `splatserve-demo.pptx`，每張的講者備註寫了數字出自 LOG.md 的哪個 entry。
投影片上的數字都來自 LOG.md；現場畫面上跳出的數字（延遲、記憶體）只是當下的畫面，不要拿來當結果講。

## 角色

- A（主講）：筆電 A 接投影機，放投影片，也在 Chrome 開 monitor 並按 SplatVisor 的按鈕。
- B：筆電 B，開 StreamSplat 的使用者頁，用相機拍台下或桌上的東西。
- C：筆電 C，先開 StreamVGGT 的使用者頁，之後換成 CUT3R。
- 伺服器操作員（可由 A 以外的組員兼任）：在 GPU 主機的 tmux 裡顧四個 server 的視窗，出事時照「備案」處理。

觀眾只看得到投影機，所以每個模型的畫面都要由 A 在 monitor 分頁上秀出來。

## 事前準備（開場前 60 分鐘到 10 分鐘）

### GPU 主機

1. 用含模型選擇的程式碼：PR #38 的 branch `feat/model-choice`，或它合併之後的 develop。
2. 重建 viewer，因為 banner 上三個模型的連結要新的 build 才有：

   ```bash
   cd viewer && npm ci && npm run build && cd ..
   ls viewer/dist/user.html viewer/dist/monitor.html
   ```

3. 產生這次的 control token，只在組員之間口頭傳，不要投影出來：

   ```bash
   export SPLAT_TOKEN=$(openssl rand -hex 8)
   echo "$SPLAT_TOKEN"
   ```

4. 在 tmux 開四個視窗，每個視窗先 `export SPLAT_TOKEN=<同一個值>`，再各啟動一個 server（都在 repo 根目錄）：

   ```bash
   bash bench/live.sh --static viewer/dist --no-auto-suspend --control-token "$SPLAT_TOKEN"     # StreamSplat，127.0.0.1:8765，也提供網頁
   bash bench/live.sh --model streamvggt --no-auto-suspend --control-token "$SPLAT_TOKEN"     # StreamVGGT，127.0.0.1:8766
   bash bench/live.sh --model cut3r --no-auto-suspend --control-token "$SPLAT_TOKEN"          # CUT3R，127.0.0.1:8767
   PORT=8768 NAME=splatserve-b bash bench/live.sh --no-auto-suspend --control-token "$SPLAT_TOKEN" \
     --allow-origin http://localhost:8765                                                      # 第二台 StreamSplat，搬移的目的地
   ```

   - 每個視窗印出 `SplatServe on 127.0.0.1:<port>` 才算準備好，暖機要等一下，所以至少提早 15 分鐘啟動。
   - `--no-auto-suspend` 讓使用者切到別的分頁或闔上螢幕時，session 不會被自動休眠；現在預設就是關的，明寫是為了不被預設值改變影響。
   - `--control-token` 讓只有拿到 token 的 monitor 能下指令；沒有 token 的頁面只能看，除了 `list` 和 `snapshots` 以外的指令都會被拒絕。
   - 第四台的 `--allow-origin http://localhost:8765` 讓 8765 提供的 monitor 也能看 8768；8766 和 8767 由 `bench/live.sh` 自動允許。

5. 選做的 headless 檢查：README 用 `probes/live_client.py` 檢查過三個 server，下面這個 `docker exec` 寫法是照 `bench/live.sh` 推出來的，還沒實際跑過，彩排時先跑一次確認：

   ```bash
   docker exec splatserve-live python probes/live_client.py --users 2 --duration 30 \
     --video "$(readlink -f third_party/data/kitti360/kitti360.mp4)"                            # 換 --url ws://127.0.0.1:8766 或 8767 檢查另外兩台
   ```

   看到 `LIVE_CLIENT_OK` 才算通過。

### 三台筆電

1. 每台筆電開一個終端機，建立到 GPU 主機的四條 tunnel，並一直開著：

   ```bash
   ssh -N -o ServerAliveInterval=15 \
     -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 -L 8767:127.0.0.1:8767 -L 8768:127.0.0.1:8768 <GPU 主機>
   ```

   8768 一定要有，因為 session 搬到 8768 時，瀏覽器會跟著連到自己的 127.0.0.1:8768。
2. 用 Chrome 開 http://localhost:8765/ ，不要用 127.0.0.1。
   monitor 連的是 `ws://localhost:8765`，從 127.0.0.1 開的頁面會被 server 的來源檢查拒絕（4006），而且瀏覽器只在 localhost 或 https 允許相機。
3. 首頁的 banner 有三個模型的使用者頁連結：`user.html?server=ws://localhost:8765`、`8766`、`8767`。
4. B 和 C 先各開一次使用者頁，選「相機」、按「連線」並允許相機權限，確認有畫面後按「中斷」。
5. B 和 C 另外準備一個影片檔當相機的備案，例如從 GPU 主機複製 `third_party/data/kitti360/kitti360.mp4`，使用者頁按「影片檔」就能用。

### 筆電 A 的分頁

依序開好這些分頁，按 F11 全螢幕，網址列上的 token 才不會被投影出來：

1. 投影片 `splatserve-demo.pptx`。
2. StreamSplat 的 monitor：`http://localhost:8765/monitor.html?token=<token>&peers=ws://127.0.0.1:8768`。
3. StreamVGGT 的 monitor：`http://localhost:8765/monitor.html?server=ws://localhost:8766&token=<token>`。
4. CUT3R 的 monitor：`http://localhost:8765/monitor.html?server=ws://localhost:8767&token=<token>`。
5. 第二台 StreamSplat 的 monitor：`http://localhost:8765/monitor.html?server=ws://localhost:8768&token=<token>`。

### 備用影片

彩排時在筆電 A 錄一段約 3 分鐘的螢幕錄影：monitor 上兩位使用者、切換三個模型、按一輪 SplatVisor 的按鈕。
影片存在筆電 A 的桌面和一支隨身碟，開場前確認能播放。

## 流程（分鐘:秒）

| 時間 | 誰 | 做什麼 | 觀眾該注意到什麼 |
|---|---|---|---|
| 0:00-0:30 | A | 投影片 1，介紹題目和組員。 | 題目：很多人即時上傳影片，一張 GPU 替每個人重建 3D。 |
| 0:30-1:30 | A | 投影片 2，講問題和目標。 | 每人每秒一張 keyframe，最差使用者的 p95 要在 1 秒內。 |
| 1:30-2:30 | A | 投影片 3，指著圖講瀏覽器、tunnel、每個模型一台 server、共用一張 GPU。 | 每個模型是自己的 process 和 container，monitor 拿 token 下指令。 |
| 2:30-3:00 | A | 投影片 4，說明等一下會看到的兩種頁面。 | 筆電上是使用者頁，投影機上是 monitor。 |
| 3:00-3:45 | A、B | A 切到 StreamSplat 的 monitor 分頁；B 開 StreamSplat 使用者頁，選「相機」、按「連線」，對著台下。 | monitor 上多出一位 user 的畫面，每秒跟著鏡頭更新一次。 |
| 3:45-4:15 | B | B 在自己的頁面拖曳畫面，再按「側面」「俯視」；B 把筆電轉向觀眾。 | 結果是有深度的 3D，不是平面照片。 |
| 4:15-4:45 | C、A | C 開 StreamVGGT 使用者頁，選「相機」、按「連線」；A 切到 8766 的 monitor 分頁。 | 同一個頁面換了模型；不確定的地方（天空、遠處）變成灰色。 |
| 4:45-5:15 | C、A | C 回首頁改開 CUT3R 使用者頁；A 切到 8767 的 monitor 分頁。 | CUT3R 連沒有紋理的近處平面（例如白牆）也會變淡。 |
| 5:15-5:30 | A | 切回投影片；C 留在 CUT3R。 | |
| 5:30-6:00 | A | 投影片 5，選模型。 | 一個連結就是一個模型；三個模型目前量到的東西不一樣多。 |
| 6:00-6:30 | A | 投影片 6，SplatVisor 的動詞和 VM 的對應。 | 米色兩列（hibernate、preempt）是整台 server，其他是單一 session。 |
| 6:30-6:50 | A | 切到 StreamSplat 的 monitor；在 B 那列把規格從 M 改成 L。 | B 的頁面「每幾秒一張」變成 0.50 s，monitor 的「計畫」負載上升。 |
| 6:50-7:10 | A | 按 B 的「暫停」，數兩秒，再按「恢復」。 | 暫停時 B 的畫面不再更新；恢復後從原本的狀態接著走。 |
| 7:10-7:30 | A | 按 B 的「休眠」，再按「恢復」。 | 狀態變「休眠」；一個 session 的狀態很小，GPU 記憶體的數字可能只降一點；恢復後繼續。 |
| 7:30-7:55 | A、B | 按 B 的「快照」；請 B 把相機轉向別處；再從 B 的「還原…」選剛剛的快照。 | B 的畫面立刻跳回拍快照時的場景。 |
| 7:55-8:20 | A | 從 B 的「搬到…」選 `ws://127.0.0.1:8768`，再切到 8768 的 monitor 分頁。 | B 的頁面右上角變成 127.0.0.1:8768，並寫著工作階段已搬過去；keyframe 編號接著數，沒有斷掉。 |
| 8:20-8:30 | A | 切回投影片。 | |
| 8:30-9:15 | A | 投影片 7，目前的數字，一定要講條件：哪張 GPU、驅動更新前或後、每秒一張、最差使用者 p95 在 1 秒內。 | 驅動更新後，10 人和 14 人重測失敗；23 人那組沒有重測，但單人連續跑只剩每秒 22.4 個 update，不可能撐 23 人；4 人沒有重測；20 人是另一張沒更新驅動的卡。 |
| 9:15-9:40 | A | 投影片 8，下一步。 | |
| 9:40-10:00 | A | 投影片 9，開放提問；monitor 分頁留著備用。 | |

整台休眠（hibernate）和搶占批次工作（preempt）這次不現場示範：它們需要 `CUDA_CHECKPOINT`，而且當下不能有執行中的使用者；只在投影片 6 講量到的數字。

## 備案

### 某個模型的 server 掛了

1. monitor 會顯示「server 離線，重試中」，使用者頁也會斷線。
2. 主講不要停下來，直接說「這台 server 剛剛停了」，繼續講下一段。
3. 伺服器操作員看那個 tmux 視窗的錯誤訊息，先 `docker stop <名稱>`，再用同一行指令重啟；名稱是 `splatserve-live`、`splatserve-live-streamvggt`、`splatserve-live-cut3r`、`splatserve-b`。
4. 看到 `SplatServe on 127.0.0.1:<port>` 之後，使用者在頁面上重新按「連線」。
5. 如果掛的是 StreamVGGT 或 CUT3R，就跳過那一段，只示範還活著的模型。
6. 如果掛的是 8765，網頁和 StreamSplat 都沒了：直接播備用影片，等重啟完再回到現場畫面。
7. 搬移失敗時，session 會留在原本的 server 繼續跑；說一句「搬移沒成功，使用者沒有受影響」，然後往下走。

### 網路斷了

1. 筆電的 ssh tunnel 斷掉時，先在那台筆電重跑一次上面的 `ssh -N ...` 指令。
2. 30 秒內接不回來，A 就在筆電 A 播備用影片，照流程表同樣的順序口頭講解每個按鈕。
3. 影片播完直接接投影片 7，不要再嘗試連線。
