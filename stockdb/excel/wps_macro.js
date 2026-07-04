/**
 * WPS 表格自定义函数：=STOCK_DATA(code, [start], [end], [frequency], [fields])
 * 用法：在 WPS 单元格输入 =GP("600633", "20260620", "20260626", "1d", "date,close,pct_chg")
 */
function GP(code, start_date, end_date, frequency, fields) {
    frequency = frequency || "1d";
    start_date = start_date ? String(start_date) : "";
    end_date = end_date ? String(end_date) : "";
    fields = fields || "date,code,name,open,high,low,close,volume,amount";

    var host = "127.0.0.1";
    var port = 7899;

    var isMinFreq = ["1m", "5m", "15m", "30m", "60m"].indexOf(frequency) !== -1;
    if (isMinFreq) {
        if (start_date && start_date.length === 8) {
            if (!end_date) end_date = start_date + "235959";
            start_date += "000000";
        }
        if (end_date && end_date.length === 8) end_date += "235959";
    }

    var k2 = "all:";
    if (start_date && end_date) {
        k2 = "fwd:" + start_date + "," + end_date;
    } else if (start_date) {
        k2 = "key:" + start_date;
    }

    var table = isMinFreq ? "分钟k" : "日k";
    var url = "http://" + host + ":" + port + "/?cmd=vals" +
              "&t=" + encodeURIComponent(table) +
              "&k1=" + encodeURIComponent("key:" + code) +
              "&k2=" + encodeURIComponent(k2);

    var rawData = [];
    try {
        var xhr = new ActiveXObject("MSXML2.ServerXMLHTTP");
        xhr.open("GET", url, false);
        xhr.send();
        if (xhr.status === 200) rawData = JSON.parse(xhr.responseText);
        else return [["连接错误", xhr.status]];
    } catch (e) {
        try {
            var xhr2 = new XMLHttpRequest();
            xhr2.open("GET", url, false);
            xhr2.send();
            if (xhr2.status === 200) rawData = JSON.parse(xhr2.responseText);
            else return [["连接错误", xhr2.status]];
        } catch (e2) {
            return [["无法连接数据库", "请确保 stockdb server 已启动"]];
        }
    }

    rawData = rawData.filter(function(item) { return item !== null && typeof item === "object"; });
    if (!rawData.length) return [["无数据"]];

    var processed = rawData.sort(function(a, b) { return (a.date || 0) - (b.date || 0); });
    if (frequency === "1w" || frequency === "1M") processed = mergePeriod(processed, frequency);
    else if (["5m", "15m", "30m", "60m"].indexOf(frequency) !== -1) processed = mergeMinutes(processed, frequency);

    processed.sort(function(a, b) { return (b.date || 0) - (a.date || 0); });

    var fieldsList = fields.split(",").map(function(f) { return f.trim(); });
    var result = [fieldsList];
    processed.forEach(function(item) {
        result.push(fieldsList.map(function(f) { return item[f] !== undefined ? item[f] : ""; }));
    });
    return result;
}

function mergePeriod(data, frequency) {
    var sorted = data.sort(function(a, b) { return (a.date || 0) - (b.date || 0); });
    var groups = {};
    sorted.forEach(function(item) {
        var s = String(item.date);
        var dt = new Date(parseInt(s.slice(0,4)), parseInt(s.slice(4,6))-1, parseInt(s.slice(6,8)));
        var key;
        if (frequency === "1w") {
            var iso = getISOWeek(dt);
            key = iso[0] + "_W" + String(iso[1]).padStart(2, "0");
        } else {
            key = s.slice(0,4) + "_M" + s.slice(4,6);
        }
        if (!groups[key]) groups[key] = [];
        groups[key].push(item);
    });
    var merged = [];
    Object.keys(groups).sort().forEach(function(k) {
        var items = groups[k];
        var first = items[0], last = items[items.length-1];
        var high = Math.max.apply(null, items.map(function(x) { return x.high || 0; }));
        var low = Math.min.apply(null, items.map(function(x) { return x.low || 1e9; }));
        var volume = items.reduce(function(a, x) { return a + (x.volume || 0); }, 0);
        var amount = items.reduce(function(a, x) { return a + (x.amount || 0); }, 0);
        var pre = merged.length ? merged[merged.length-1].close : (first.pre_close || first.open);
        var item = { date: last.date, code: last.code, name: last.name || "", open: first.open, high: high, low: low, close: last.close, pre_close: pre, volume: volume, amount: amount };
        if (pre) { item.pct_chg = +(((item.close - pre)/pre)*100).toFixed(3); item.amplitude = +(((high-low)/pre)*100).toFixed(3); }
        merged.push(item);
    });
    return merged;
}

function mergeMinutes(data, frequency) {
    var interval = parseInt(frequency);
    var sorted = data.sort(function(a, b) { return (a.date || 0) - (b.date || 0); });
    var groups = {};
    sorted.forEach(function(item) {
        var s = String(item.date);
        if (s.length < 14) return;
        var h = parseInt(s.slice(8,10)), m = parseInt(s.slice(10,12));
        var total = h * 60 + m;
        var endMins = (Math.floor((total - 1) / interval) + 1) * interval;
        var key = s.slice(0,8) + "_" + endMins;
        if (!groups[key]) groups[key] = [];
        groups[key].push(item);
    });
    var merged = [];
    Object.keys(groups).sort().forEach(function(k) {
        var items = groups[k];
        var first = items[0], last = items[items.length-1];
        var high = Math.max.apply(null, items.map(function(x) { return x.high || 0; }));
        var low = Math.min.apply(null, items.map(function(x) { return x.low || 1e9; }));
        var volume = items.reduce(function(a, x) { return a + (x.volume || 0); }, 0);
        var amount = items.reduce(function(a, x) { return a + (x.amount || 0); }, 0);
        var parts = k.split("_");
        var d = parts[0];
        var em = parseInt(parts[1]);
        var eh = Math.floor(em/60), emin = em%60;
        if (eh >= 24) { eh = 23; emin = 59; }
        var date = parseInt(d + String(eh).padStart(2, "0") + String(emin).padStart(2, "0") + "00");
        var pre = merged.length ? merged[merged.length-1].close : (first.pre_close || first.open);
        var item = { date: date, code: last.code, name: last.name || "", open: first.open, high: high, low: low, close: last.close, pre_close: pre, volume: volume, amount: amount };
        if (pre) { item.pct_chg = +(((item.close - pre)/pre)*100).toFixed(3); item.amplitude = +(((high-low)/pre)*100).toFixed(3); }
        merged.push(item);
    });
    return merged;
}

function getISOWeek(date) {
    var d = new Date(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()));
    var dayNum = d.getUTCDay() || 7;
    d.setUTCDate(d.getUTCDate() + 4 - dayNum);
    var ys = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
    var w = Math.ceil((((d - ys) / 86400000) + 1) / 7);
    return [d.getUTCFullYear(), w];
}
