// MediaPipe Tasks Vision（ObjectDetector）を CDN から ESM import
import { ObjectDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.2";

let objectDetector = null;
let lastObjectUrl = null;

function setStatus(msg) {
    $("#status").text(msg);
}

function resetUI() {
    $("#labels").html(`<li class="muted">まだ結果がありません</li>`);
    $("#punResult").text("まだ結果がありません").addClass("muted");

    const img = $("#previewImg").get(0);
    img.removeAttribute("src");
    img.style.display = "none";
    $("#emptyHint").show();

    if (lastObjectUrl) {
        URL.revokeObjectURL(lastObjectUrl);
        lastObjectUrl = null;
    }
}

async function waitImageReady(imgEl) {
    // decode() があればそれを優先（読み込み完了を Promise で待てる）
    if (imgEl.decode) {
        await imgEl.decode();
        return;
    }
    await new Promise((resolve, reject) => {
        imgEl.onload = () => resolve();
        imgEl.onerror = reject;
    });
}

function dedupeTopLabels(result, max = 5) {
    // 同じカテゴリが複数回出るので「カテゴリ名ごとに最大score」を残す
    const best = new Map();
    for (const det of (result?.detections ?? [])) {
        const cat = det?.categories?.[0];
        if (!cat?.categoryName) continue;
        const prev = best.get(cat.categoryName);
        if (prev == null || cat.score > prev) best.set(cat.categoryName, cat.score);
    }
    return [...best.entries()]
        .map(([name, score]) => ({ name, score }))
        .sort((a, b) => b.score - a.score)
        .slice(0, max);
}

async function translateEnToJa(text) {
    // MyMemory 翻訳API（例：GET パラメータ q / langpair） :contentReference[oaicite:7]{index=7}
    // 返り値は responseData.translatedText を使う :contentReference[oaicite:8]{index=8}
    const url =
        "https://api.mymemory.translated.net/get?q=" +
        encodeURIComponent(text) +
        "&langpair=en|ja";

    const res = await fetch(url);
    const data = await res.json();
    return data?.responseData?.translatedText || text;
}

async function fetchPunFromJokeAPI(keywordEn) {
    // JokeAPI:
    // - type=single で単発ジョークに限定 :contentReference[oaicite:9]{index=9}
    // - safe-mode で安全寄りに :contentReference[oaicite:10]{index=10}
    // - contains=... でキーワードを含むものだけ :contentReference[oaicite:11]{index=11}
    const base = "https://v2.jokeapi.dev/joke/Pun?type=single&safe-mode";

    // まずはキーワード一致を狙う
    let url = base + "&contains=" + encodeURIComponent(keywordEn);
    let res = await fetch(url);
    let data = await res.json();

    // 見つからない/エラーならランダムPunへフォールバック
    if (data?.error) {
        res = await fetch(base);
        data = await res.json();
    }

    if (data?.error) {
        throw new Error(data?.message || "JokeAPI error");
    }

    if (data.type === "single") return data.joke;
    // 念のため twopart が返った場合
    return `${data.setup}\n${data.delivery}`;
}

function renderLabels(list) {
    if (!list.length) {
        $("#labels").html(`<li class="muted">検出結果がありません（別の画像で試してください）</li>`);
        return;
    }

    const items = list
        .map((x) => `<li>${escapeHtml(x.name)}（${Math.round(x.score * 100)}%）</li>`)
        .join("");
    $("#labels").html(items);
}

function escapeHtml(s) {
    return String(s)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

async function initObjectDetector() {
    setStatus("モデルを読み込み中...（初回は数秒かかることがあります）");

    // WASM の置き場（CodePen公式デモの例） :contentReference[oaicite:12]{index=12}
    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.2/wasm"
    );

    // モデル（公式ガイドにも例あり） :contentReference[oaicite:13]{index=13}
    const modelUrl =
        "https://storage.googleapis.com/mediapipe-tasks/object_detector/efficientdet_lite0_uint8.tflite";

    // GPU が失敗する環境もあるので、失敗したら CPU に落とす
    try {
        objectDetector = await ObjectDetector.createFromOptions(vision, {
            baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
            scoreThreshold: 0.5,
            runningMode: "IMAGE",
        });
    } catch (e) {
        objectDetector = await ObjectDetector.createFromOptions(vision, {
            baseOptions: { modelAssetPath: modelUrl, delegate: "CPU" },
            scoreThreshold: 0.5,
            runningMode: "IMAGE",
        });
    }

    setStatus("準備OK。画像を読み込んでください。");
}

async function runPipelineForImage(imgEl) {
    if (!objectDetector) {
        alert("ObjectDetector の準備中です。少し待ってから再度お試しください。");
        return;
    }

    setStatus("画像を解析中...（少し待ってください）");

    // detect() は同期で走り、UIをブロックし得ます :contentReference[oaicite:14]{index=14}
    const result = objectDetector.detect(imgEl);

    const top = dedupeTopLabels(result, 5);
    renderLabels(top);

    if (!top.length) {
        $("#punResult").text("検出できませんでした。別の画像でお試しください。").removeClass("muted");
        setStatus("準備OK。別の画像も試せます。");
        return;
    }

    const bestLabelEn = top[0].name;          // 例: "dog"
    const bestLabelJa = await translateEnToJa(bestLabelEn);

    // ジョーク取得（英語）
    const jokeEn = await fetchPunFromJokeAPI(bestLabelEn);

    // 表示（日本語訳は“意味”として添える。ダジャレとしては崩れやすいので英語も残す）
    const jokeJa = await translateEnToJa(jokeEn);

    $("#punResult")
        .removeClass("muted")
        .text(
            `検出ワード: ${bestLabelJa}（${bestLabelEn}）\n\n` +
            `JokeAPI: ${jokeEn}\n\n` +
            `参考訳: ${jokeJa}`
        );

    setStatus("完了。別の画像も読み込めます。");
}

$(async function () {
    // 初期UI
    resetUI();

    // 初期化開始
    try {
        await initObjectDetector();
    } catch (e) {
        console.error(e);
        setStatus("初期化に失敗しました。ネットワークやブラウザ環境を確認してください。");
    }

    // 画像選択
    $("#btnPick").on("click", () => $("#fileInput").trigger("click"));

    $("#fileInput").on("change", async function () {
        const file = this.files?.[0];
        if (!file) return;

        // 画像表示
        if (lastObjectUrl) URL.revokeObjectURL(lastObjectUrl);
        lastObjectUrl = URL.createObjectURL(file);

        const imgEl = $("#previewImg").get(0);
        imgEl.src = lastObjectUrl;
        imgEl.style.display = "block";
        $("#emptyHint").hide();

        try {
            await waitImageReady(imgEl);
            await runPipelineForImage(imgEl);
        } catch (e) {
            console.error(e);
            setStatus("処理中にエラーが発生しました。別の画像でお試しください。");
        }
    });

    // クリア
    $("#btnClear").on("click", () => {
        // input の選択状態も戻す
        $("#fileInput").val("");
        resetUI();
        setStatus(objectDetector ? "準備OK。画像を読み込んでください。" : "初期化中...");
    });
});
