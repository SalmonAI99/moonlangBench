/* Local ProgramBench MoonBit Trajectory + Artifacts Viewer.
 * Based on ProgramBench's trace_view.js architecture, adapted to serve local
 * trajectories, eval.json test results, and attached MoonBit source artifacts.
 */
(function () {
  'use strict';

  var FOCUS_MAX_LINES = 24;

  function esc(s) {
    return String(s === null || s === undefined ? '' : s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }

  function fmtCost(v) {
    if (v === null || v === undefined) return '–';
    return '$' + (v < 1000 ? v.toFixed(2) : Math.round(v).toLocaleString());
  }

  function fmtNum(v) {
    return v === null || v === undefined ? '–' : Math.round(v).toLocaleString();
  }

  function fmtTokens(v) {
    if (v === null || v === undefined) return '–';
    if (v >= 1e6) return (v / 1e6).toFixed(2) + 'M';
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'k';
    return String(Math.round(v));
  }

  function fmtBytes(n) {
    if (!n && n !== 0) return '–';
    if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
    return n + ' B';
  }

  function fmtClock(seconds) {
    if (seconds === null || seconds === undefined || isNaN(seconds)) return '';
    var s = Math.max(0, Math.round(seconds));
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    function p(n) { return (n < 10 ? '0' : '') + n; }
    return p(h) + ':' + p(m) + ':' + p(sec);
  }

  function fmtDuration(seconds) {
    if (!seconds && seconds !== 0) return '–';
    if (seconds < 60) return seconds.toFixed(1) + 's';
    var m = Math.floor(seconds / 60);
    if (m < 60) return m + 'm ' + Math.round(seconds % 60) + 's';
    return Math.floor(m / 60) + 'h ' + (m % 60) + 'm';
  }

  function num(v) { return typeof v === 'number' && !isNaN(v) ? v : 0; }

  function cleanOutput(raw) {
    if (typeof raw !== 'string') return '';
    var m = raw.match(/<output>\n?([\s\S]*?)\n?<\/output>/);
    if (m) return m[1];
    var head = raw.match(/<output_head>\n?([\s\S]*?)\n?<\/output_head>/);
    var tail = raw.match(/<output_tail>\n?([\s\S]*?)\n?<\/output_tail>/);
    if (head && tail) {
      var elided = raw.match(/<elided_chars>\n?([\s\S]*?)\n?<\/elided_chars>/);
      return head[1] + '\n\n… ' + (elided ? elided[1].trim() : 'output elided') + ' …\n\n' + tail[1];
    }
    return raw;
  }

  function returncodeOf(raw, msg) {
    var rc = msg && msg.extra ? msg.extra.returncode : undefined;
    if (rc !== undefined && rc !== null) return rc;
    var m = typeof raw === 'string' ? raw.match(/<returncode>(-?\d+)<\/returncode>/) : null;
    return m ? parseInt(m[1], 10) : null;
  }

  function isAssistant(msg) {
    return msg && (msg.object === 'response' || msg.role === 'assistant');
  }

  function toolResult(msg) {
    if (!msg || typeof msg !== 'object') return null;
    var ts = msg.extra && msg.extra.timestamp;
    if (msg.type === 'function_call_output') {
      return { raw: msg.output || '', callId: msg.call_id || null, ts: ts, returncode: returncodeOf(msg.output, msg) };
    }
    if (msg.role === 'tool') {
      var c = msg.content;
      if (Array.isArray(c)) c = c.map(function (x) { return x && x.text || ''; }).join('');
      return { raw: c || '', callId: msg.tool_call_id || null, ts: ts, returncode: returncodeOf(c, msg) };
    }
    if (msg.role === 'user' && Array.isArray(msg.content)) {
      var parts = [], id = null;
      msg.content.forEach(function (part) {
        if (!part || part.type !== 'tool_result') return;
        id = id || part.tool_use_id || null;
        var pc = part.content;
        if (Array.isArray(pc)) pc = pc.map(function (x) { return x && x.text || ''; }).join('');
        if (typeof pc === 'string') parts.push(pc);
      });
      if (parts.length) {
        var raw = parts.join('\n');
        return { raw: raw, callId: id, ts: ts, returncode: returncodeOf(raw, msg) };
      }
    }
    return null;
  }

  function parseCommand(argsJson) {
    if (typeof argsJson !== 'string') {
      return argsJson && typeof argsJson === 'object' ? (argsJson.command || '') : '';
    }
    try {
      var a = JSON.parse(argsJson);
      return a.command || a.cmd || argsJson;
    } catch (e) {
      return argsJson;
    }
  }

  function readAssistant(msg) {
    var out = { text: '', reasoning: '', calls: [], usage: null, cost: null, ts: null, model: null };
    var extra = msg.extra || {};
    out.cost = typeof extra.cost === 'number' ? extra.cost : null;
    out.ts = typeof extra.timestamp === 'number' ? extra.timestamp : null;

    if (msg.object === 'response') {
      out.model = msg.model || null;
      (msg.output || []).forEach(function (item) {
        if (item.type === 'reasoning') {
          var t = [].concat(item.summary || [], item.content || [])
            .map(function (x) { return x && x.text || ''; }).join('\n').trim();
          if (t) out.reasoning += (out.reasoning ? '\n\n' : '') + t;
        } else if (item.type === 'message') {
          var txt = (item.content || [])
            .filter(function (c) { return c.type === 'output_text' || c.type === 'text'; })
            .map(function (c) { return c.text || ''; }).join('').trim();
          if (txt) out.text += (out.text ? '\n\n' : '') + txt;
        } else if (item.type === 'function_call') {
          out.calls.push({ id: item.call_id || item.id || null, name: item.name || 'bash', command: parseCommand(item.arguments) });
        }
      });
      var u = msg.usage || {};
      out.usage = {
        input: num(u.input_tokens),
        output: num(u.output_tokens),
        cached: num(u.input_tokens_details && u.input_tokens_details.cached_tokens),
        cacheWrite: 0,
        reasoning: num(u.output_tokens_details && u.output_tokens_details.reasoning_tokens),
      };
      return out;
    }

    var content = msg.content;
    if (Array.isArray(content)) {
      content.forEach(function (b) {
        if (!b || typeof b !== 'object') return;
        if (b.type === 'thinking' || b.type === 'redacted_thinking') {
          var t = (b.thinking || '').trim();
          if (t) out.reasoning += (out.reasoning ? '\n\n' : '') + t;
        } else if (b.type === 'text' || b.type === 'output_text') {
          var txt = (b.text || '').trim();
          if (txt) out.text += (out.text ? '\n\n' : '') + txt;
        } else if (b.type === 'tool_use') {
          out.calls.push({ id: b.id || null, name: b.name || 'bash', command: parseCommand(b.input) });
        }
      });
    } else if (typeof content === 'string') {
      out.text = content.trim();
    }

    (msg.tool_calls || []).forEach(function (tc) {
      var fn = tc.function || {};
      out.calls.push({ id: tc.id || null, name: fn.name || tc.name || 'bash', command: parseCommand(fn.arguments) });
    });

    var resp = extra.response || {};
    var choiceMsg = (resp.choices && resp.choices[0] && resp.choices[0].message) || {};
    var reasoningContent = msg.reasoning_content || choiceMsg.reasoning_content;
    if (reasoningContent && String(reasoningContent).trim()) {
      out.reasoning = String(reasoningContent).trim() + (out.reasoning ? '\n\n' + out.reasoning : '');
    }
    out.model = resp.model || msg.model || null;

    var ru = resp.usage;
    if (ru) {
      if (ru.prompt_tokens !== undefined || ru.completion_tokens !== undefined) {
        out.usage = {
          input: num(ru.prompt_tokens),
          output: num(ru.completion_tokens),
          cached: num(ru.prompt_tokens_details && ru.prompt_tokens_details.cached_tokens),
          cacheWrite: 0,
          reasoning: num(ru.completion_tokens_details && ru.completion_tokens_details.reasoning_tokens),
        };
      } else {
        out.usage = {
          input: num(ru.input_tokens),
          output: num(ru.output_tokens),
          cached: num(ru.cache_read_input_tokens),
          cacheWrite: num(ru.cache_creation_input_tokens),
          reasoning: num(ru.output_tokens_details && ru.output_tokens_details.thinking_tokens),
        };
      }
    }

    if (!out.calls.length && Array.isArray(extra.actions)) {
      extra.actions.forEach(function (a) {
        out.calls.push({ id: a.tool_call_id || null, name: 'bash', command: a.command || '' });
      });
    }
    return out;
  }

  function parseTrajectory(data) {
    var messages = Array.isArray(data.messages) ? data.messages : [];
    var info = data.info || {};
    var cfg = info.config || {};
    var turns = [];
    var systemPrompt = '';
    var instancePrompt = '';
    var exitStatus = info.exit_status || '';
    var sawFirstUser = false;

    messages.forEach(function (msg) {
      if (!msg || typeof msg !== 'object') return;
      if (msg.role === 'system') { systemPrompt = typeof msg.content === 'string' ? msg.content : systemPrompt; return; }
      if (msg.role === 'exit') { exitStatus = (msg.extra && msg.extra.exit_status) || exitStatus; return; }

      var result = toolResult(msg);
      if (result) {
        var last = turns[turns.length - 1];
        if (!last) return;
        var slot = null;
        if (result.callId) {
          slot = last.actions.filter(function (a) { return a.id === result.callId && a.output === null; })[0] || null;
        }
        if (!slot) slot = last.actions.filter(function (a) { return a.output === null; })[0] || null;
        if (!slot) { slot = { id: result.callId, command: '', output: null, returncode: null }; last.actions.push(slot); }
        slot.output = cleanOutput(result.raw);
        slot.returncode = result.returncode;
        slot.ts = result.ts;
        if (result.ts && last.ts) slot.duration = result.ts - last.ts;
        return;
      }

      if (msg.role === 'user' && !sawFirstUser) {
        sawFirstUser = true;
        if (typeof msg.content === 'string') instancePrompt = msg.content;
        return;
      }

      if (!isAssistant(msg)) return;

      var a = readAssistant(msg);
      turns.push({
        n: turns.length + 1,
        ts: a.ts,
        text: a.text,
        reasoning: a.reasoning,
        cost: a.cost,
        usage: a.usage,
        model: a.model,
        actions: a.calls.map(function (c) {
          return { id: c.id, name: c.name, command: c.command, output: null, returncode: null };
        }),
      });
    });

    var stamps = turns.map(function (t) { return t.ts; }).filter(Boolean);
    var t0 = stamps.length ? Math.min.apply(null, stamps) : null;
    var tEnd = t0;
    turns.forEach(function (t) {
      t.elapsed = t.ts && t0 ? t.ts - t0 : null;
      t.actions.forEach(function (act) { if (act.ts && act.ts > tEnd) tEnd = act.ts; });
      if (t.ts && t.ts > tEnd) tEnd = t.ts;
    });

    var stats = info.model_stats || {};
    var totals = { input: 0, output: 0, cached: 0, cacheWrite: 0, reasoning: 0, cost: 0 };
    turns.forEach(function (t) {
      if (t.usage) {
        totals.input += num(t.usage.input);
        totals.output += num(t.usage.output);
        totals.cached += num(t.usage.cached);
        totals.cacheWrite += num(t.usage.cacheWrite);
        totals.reasoning += num(t.usage.reasoning);
      }
      totals.cost += num(t.cost);
    });

    return {
      format: data.trajectory_format || '',
      miniVersion: info.mini_version || '',
      modelName: (cfg.model && cfg.model.model_name) || (turns[0] && turns[0].model) || '',
      instanceId: info.instance_id || data.instance_id || '',
      exitStatus: exitStatus,
      stepLimit: cfg.agent && cfg.agent.step_limit,
      systemPrompt: systemPrompt,
      instancePrompt: instancePrompt,
      nMessages: messages.length,
      apiCalls: stats.api_calls || turns.length,
      instanceCost: typeof stats.instance_cost === 'number' ? stats.instance_cost : totals.cost,
      duration: t0 && tEnd ? tEnd - t0 : null,
      totals: totals,
      turns: turns,
    };
  }

  function sparkline(values, opts) {
    opts = opts || {};
    var W = 260, H = 54, pad = 2;
    var vals = values.map(function (v) { return num(v); });
    if (!vals.length) return '';
    var max = Math.max.apply(null, vals) || 1;
    var n = vals.length;
    var x = function (i) { return pad + (n === 1 ? 0 : (i * (W - 2 * pad)) / (n - 1)); };
    var y = function (v) { return H - pad - (v / max) * (H - 2 * pad); };
    var body;
    if (opts.bars) {
      var bw = Math.max(1, (W - 2 * pad) / n - 0.5);
      body = vals.map(function (v, i) {
        var h = Math.max(v > 0 ? 1 : 0, (v / max) * (H - 2 * pad));
        return '<rect x="' + (x(i) - bw / 2).toFixed(2) + '" y="' + (H - pad - h).toFixed(2) +
          '" width="' + bw.toFixed(2) + '" height="' + h.toFixed(2) + '" class="tv-spark-bar"/>';
      }).join('');
    } else {
      var line = vals.map(function (v, i) { return (i ? 'L' : 'M') + x(i).toFixed(2) + ' ' + y(v).toFixed(2); }).join(' ');
      var area = line + ' L' + x(n - 1).toFixed(2) + ' ' + (H - pad) + ' L' + x(0).toFixed(2) + ' ' + (H - pad) + ' Z';
      body = '<path d="' + area + '" class="tv-spark-area"/><path d="' + line + '" class="tv-spark-line"/>';
    }
    return '<svg class="tv-spark" viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" aria-hidden="true">' + body + '</svg>';
  }

  function railCard(title, valueLabel, values, opts) {
    return '<div class="tv-rail-card">' +
      '<div class="tv-rail-head"><span>' + esc(title) + '</span><span class="tv-rail-val">' + esc(valueLabel) + '</span></div>' +
      sparkline(values, opts) + '</div>';
  }

  function railHtml(traj) {
    var turns = traj.turns;
    if (!turns.length) return '';
    var cum = 0;
    var cumCost = turns.map(function (t) { cum += num(t.cost); return cum; });
    var outTok = turns.map(function (t) { return t.usage ? t.usage.output : 0; });
    var ctx = turns.map(function (t) { return t.usage ? num(t.usage.input) + num(t.usage.cached) + num(t.usage.cacheWrite) : 0; });
    var outBytes = turns.map(function (t) { return t.actions.reduce(function (s, a) { return s + (a.output ? a.output.length : 0); }, 0); });
    var cmdSecs = turns.map(function (t) { return t.actions.reduce(function (s, a) { return s + num(a.duration); }, 0); });

    return '<div class="tv-rail-title">Per-turn</div>' +
      (cum > 0 ? railCard('Cumulative cost', fmtCost(cum), cumCost) : '') +
      (ctx.some(Boolean) ? railCard('Context size', fmtTokens(Math.max.apply(null, ctx)) + ' peak', ctx) : '') +
      (ctx.some(Boolean) ? railCard('Output tokens', fmtTokens(traj.totals.output) + ' total', outTok, { bars: true }) : '') +
      railCard('Observation size', fmtTokens(outBytes.reduce(function (a, b) { return a + b; }, 0)) + ' chars', outBytes, { bars: true }) +
      (cmdSecs.some(Boolean) ? railCard('Command time', fmtDuration(cmdSecs.reduce(function (a, b) { return a + b; }, 0)), cmdSecs, { bars: true }) : '') +
      '<div class="tv-rail-note">' + esc(traj.format || 'trajectory') + '</div>';
  }

  function statRow(label, value, sub, indent) {
    return '<div class="tv-stat"><span class="tv-stat-label' + (indent ? ' is-indented' : '') + '">' + esc(label) + '</span>' +
      '<span class="tv-stat-value">' + esc(value) + (sub ? ' <span class="tv-stat-sub">' + esc(sub) + '</span>' : '') + '</span></div>';
  }

  function sideHtml(ctx) {
    var traj = ctx.traj, run = ctx.run, task = ctx.task;
    var pct = ctx.score === null || ctx.score === undefined ? null : ctx.score * 100;
    var logo = run.logo ? '<img class="tv-logo" src="' + ROOT_URL + 'static/images/' + esc(run.logo) + '" alt="">' : '';

    return '<div class="tv-side-model">' + logo + '<h1>' + esc(run.model) + '</h1></div>' +
      '<div class="tv-side-task">' +
        '<a href="' + ROOT_URL + 'task/' + esc(task.id) + '/index.html">' + esc(task.repo) + '</a>' +
        '<span class="tv-chip">' + esc(task.language) + ' &rarr; MoonBit</span>' +
      '</div>' +
      (pct === null ? '' :
        '<div class="tv-score">' +
          '<div class="tv-score-num">' + pct.toFixed(1) + '<span>%</span></div>' +
          '<div class="tv-score-bar"><span style="width:' + pct.toFixed(1) + '%"></span></div>' +
          '<div class="tv-score-label">behavioral tests passed</div>' +
        '</div>') +
      '<div class="tv-stats">' +
        statRow('Target lang', 'MoonBit only') +
        statRow('Harness', (run.agent || 'mini-SWE-agent')) +
        statRow('Turns', fmtNum(traj.turns.length), traj.stepLimit ? '/ ' + fmtNum(traj.stepLimit) + ' limit' : '') +
        statRow('Duration', fmtDuration(traj.duration)) +
        statRow('Cost', traj.instanceCost ? fmtCost(traj.instanceCost) : '–') +
        statRow('Exit status', traj.exitStatus || '–') +
      '</div>' +
      '<div class="tv-stats">' +
        '<div class="tv-stats-title">Token usage</div>' +
        statRow('Input', fmtTokens(traj.totals.input)) +
        (traj.totals.cached ? statRow('Cache read', fmtTokens(traj.totals.cached)) : '') +
        statRow('Output', fmtTokens(traj.totals.output)) +
        (traj.totals.reasoning ? statRow('of which reasoning', fmtTokens(traj.totals.reasoning), '', true) : '') +
      '</div>' +
      '<div class="tv-side-links">' +
        '<a href="' + esc(ctx.trajUrl) + '" target="_blank" rel="noopener">Raw trajectory JSON &#8599;</a>' +
        '<a href="' + esc(ctx.evalUrl) + '" target="_blank" rel="noopener">Raw eval JSON &#8599;</a>' +
        '<a id="tvTarball" href="' + esc(ctx.tarUrl) + '" download>Download submission.tar.gz &#8599;</a>' +
        '<a href="' + ROOT_URL + 'run/' + esc(run.slug) + '/index.html">All tasks in this run &rarr;</a>' +
      '</div>' +
      '<div class="tv-side-id">' + esc(traj.instanceId) + '</div>';
  }

  function outputBlock(action, density) {
    var out = action.output;
    if (out === null || out === undefined) return '<div class="tv-out tv-out-missing">no output recorded</div>';
    var trimmed = out.replace(/\s+$/, '');
    if (!trimmed) return '<div class="tv-out tv-out-empty">(no output)</div>';
    var lines = trimmed.split('\n');
    var long = lines.length > FOCUS_MAX_LINES;
    var collapsed = density === 'focus' && long;
    var shown = collapsed ? lines.slice(0, FOCUS_MAX_LINES).join('\n') : trimmed;
    return '<div class="tv-out' + (collapsed ? ' is-collapsed' : '') + '">' +
      '<div class="tv-out-head"><span>output</span>' +
        (long ? '<button class="tv-out-toggle" data-full="' + esc(trimmed) + '">' +
          (collapsed ? '+ show all ' + lines.length + ' lines' : '&minus; collapse') + '</button>' : '') +
      '</div>' +
      '<pre class="tv-out-body">' + esc(shown) + '</pre></div>';
  }

  function turnBlock(turn, density) {
    var parts = [];
    if (turn.reasoning) {
      parts.push('<details class="tv-think"' + (density === 'full' ? ' open' : '') + '>' +
        '<summary>Thinking <span class="tv-think-len">' + fmtTokens(turn.reasoning.length) + ' chars</span></summary>' +
        '<div class="tv-think-body">' + esc(turn.reasoning) + '</div></details>');
    }
    if (turn.text) {
      parts.push('<div class="tv-say">' + esc(turn.text) + '</div>');
    }
    turn.actions.forEach(function (action) {
      var rc = action.returncode;
      parts.push('<div class="tv-action">' +
        '<div class="tv-cmd-head"><span class="tv-tool">' + esc(action.name || 'bash') + '</span>' +
          (rc !== null && rc !== undefined && rc !== 0 ? '<span class="tv-rc">exit ' + esc(rc) + '</span>' : '') +
        '</div>' +
        '<pre class="tv-cmd"><span class="tv-prompt-sign">$</span> ' + esc(action.command || '') + '</pre>' +
        outputBlock(action, density) + '</div>');
    });
    if (!parts.length) parts.push('<div class="tv-say tv-say-empty">(empty turn)</div>');
    var cost = turn.cost ? '<span class="tv-turn-cost">' + fmtCost(turn.cost) + '</span>' : '';
    return '<div class="tv-turn" id="turn-' + turn.n + '" data-turn="' + turn.n + '">' +
      '<div class="tv-gutter"><span class="tv-turn-n">#' + turn.n + '</span><span class="tv-turn-time">' + esc(fmtClock(turn.elapsed)) + '</span>' + cost + '</div>' +
      '<div class="tv-turn-body">' + parts.join('') + '</div></div>';
  }

  function renderTimeline(traj, density) {
    document.getElementById('tvTimeline').innerHTML =
      traj.turns.map(function (t) { return turnBlock(t, density); }).join('') +
      '<div class="tv-end"><span class="tv-end-dot"></span>' +
      esc(traj.exitStatus ? 'Run finished — ' + traj.exitStatus : 'End of trajectory') + '</div>';
    document.getElementById('tvToolbar').hidden = false;
    document.getElementById('tvTurnMeta').innerHTML =
      '<strong>' + traj.turns.length + '</strong> turns <span class="sep">·</span> ' +
      '<strong>' + fmtNum(traj.apiCalls) + '</strong> API calls <span class="sep">·</span> ' +
      '<span class="tv-dim">' + traj.nMessages + ' source messages</span>';
  }

  function testsHtml(evalData, err) {
    if (err || !evalData) return '<div class="tv-note">No evaluation results available.</div>';
    var results = evalData.test_results || [];
    if (!results.length) return '<div class="tv-note">No test results recorded.</div>';
    var groups = {}, passed = 0;
    results.forEach(function (t) {
      var name = t.name || '';
      var mod = (t.branch ? t.branch + '/' : '') + (name.split('.').slice(0, -1).join('.') || 'tests');
      var leaf = name.split('.').slice(-1)[0];
      (groups[mod] = groups[mod] || []).push({ leaf: leaf, status: t.status });
      if (t.status === 'passed') passed++;
    });
    var pct = (passed / results.length) * 100;
    var head = '<div class="tv-tests-head">' +
      '<div><strong>' + passed + '</strong> / ' + results.length + ' raw evaluation tests passed (' + pct.toFixed(1) + '%; before benchmark filtering)</div>' +
      '<div class="tv-score-bar tv-score-bar-wide"><span style="width:' + pct.toFixed(1) + '%"></span></div></div>';
    return head + Object.keys(groups).sort().map(function (mod) {
      var tests = groups[mod];
      var nPass = tests.filter(function (t) { return t.status === 'passed'; }).length;
      var allPass = nPass === tests.length;
      return '<details class="tv-test-group"' + (allPass ? '' : ' open') + '>' +
        '<summary><span class="tv-test-mod">' + esc(mod) + '</span>' +
        '<span class="tv-test-count' + (allPass ? ' is-pass' : ' is-fail') + '">' + nPass + '/' + tests.length + '</span></summary>' +
        '<ul class="tv-test-list">' + tests.map(function (t) {
          return '<li class="tv-test tv-test-' + esc(t.status) + '"><span class="tv-test-dot"></span>' + esc(t.leaf) +
            (t.status !== 'passed' ? '<span class="tv-test-status">' + esc(t.status) + '</span>' : '') + '</li>';
        }).join('') + '</ul></details>';
    }).join('');
  }

  function artifactsHtml(art, tarUrl) {
    if (!art || !art.exists) return '<div class="tv-note">No submission archive attached for this task.</div>';
    var langs = Object.keys(art.lang_lines || {}).map(function (k) {
      return '<span class="tv-chip">' + esc(k) + ': ' + fmtNum(art.lang_lines[k]) + ' LOC</span>';
    }).join(' ');
    var head = '<div class="tv-tests-head">' +
      '<div><strong>submission.tar.gz</strong> (' + fmtBytes(art.size) + ') &middot; ' +
      '<strong>' + (art.mbt_files || 0) + '</strong> .mbt files (' + fmtNum(art.mbt_lines || 0) + ' LOC) ' +
      '<a class="trace-link" style="margin-left:10px" href="' + esc(tarUrl) + '" download>Download tarball &darr;</a></div>' +
      '<div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap">' + langs + '</div>' +
      '</div>';

    var filesHtml = (art.files || []).map(function (f, idx) {
      var openAttr = (idx < 2 && f.preview) ? ' open' : '';
      var body = f.preview != null
        ? '<pre class="tv-prompt-body"><code>' + esc(f.preview) + '</code></pre>'
        : '<div class="tv-note" style="margin:8px">Binary or non-text file (' + fmtBytes(f.size) + ') — download submission.tar.gz to inspect.</div>';
      return '<details class="tv-test-group"' + openAttr + '>' +
        '<summary><span class="tv-test-mod">' + esc(f.path) + '</span>' +
        '<span class="tv-test-count">' + esc(f.lang) + ' &middot; ' + (f.lines ? f.lines + ' lines &middot; ' : '') + fmtBytes(f.size) + '</span></summary>' +
        body + '</details>';
    }).join('');

    return head + filesHtml;
  }

  function promptHtml(traj) {
    return '<div class="tv-note">Exact system &amp; MoonBit task prompts recorded in this trajectory.</div>' +
      '<details class="tv-test-group" open><summary><span class="tv-test-mod">System prompt</span></summary>' +
      '<pre class="tv-prompt-body">' + esc(traj.systemPrompt || '(none recorded)') + '</pre></details>' +
      '<details class="tv-test-group" open><summary><span class="tv-test-mod">Task prompt (MoonBit constraint)</span></summary>' +
      '<pre class="tv-prompt-body">' + esc(traj.instancePrompt || '(none recorded)') + '</pre></details>';
  }

  function setupTabs() {
    var tabs = document.getElementById('tvTabs');
    tabs.hidden = false;
    tabs.addEventListener('click', function (e) {
      var btn = e.target.closest('.tv-tab');
      if (!btn) return;
      tabs.querySelectorAll('.tv-tab').forEach(function (b) { b.classList.toggle('is-active', b === btn); });
      document.querySelectorAll('.tv-panel').forEach(function (p) {
        p.classList.toggle('tv-hidden', p.dataset.panel !== btn.dataset.tab);
      });
      document.getElementById('tvRail').classList.toggle('tv-hidden', btn.dataset.tab !== 'trace');
    });
  }

  function setupTimelineControls(traj) {
    var density = 'focus';
    document.querySelector('.tv-seg').addEventListener('click', function (e) {
      var btn = e.target.closest('.tv-seg-btn');
      if (!btn || btn.dataset.density === density) return;
      density = btn.dataset.density;
      document.querySelectorAll('.tv-seg-btn').forEach(function (b) { b.classList.toggle('is-active', b === btn); });
      renderTimeline(traj, density);
    });

    document.getElementById('tvTimeline').addEventListener('click', function (e) {
      var btn = e.target.closest('.tv-out-toggle');
      if (!btn) return;
      var box = btn.closest('.tv-out');
      var pre = box.querySelector('.tv-out-body');
      if (box.classList.contains('is-collapsed')) {
        pre.textContent = btn.dataset.full;
        box.classList.remove('is-collapsed');
        btn.innerHTML = '&minus; collapse';
      } else {
        var lines = btn.dataset.full.split('\n');
        pre.textContent = lines.slice(0, FOCUS_MAX_LINES).join('\n');
        box.classList.add('is-collapsed');
        btn.textContent = '+ show all ' + lines.length + ' lines';
      }
    });

    var jump = document.getElementById('tvJump');
    jump.addEventListener('keydown', function (e) {
      if (e.key !== 'Enter') return;
      var n = parseInt(jump.value, 10);
      var target = document.getElementById('turn-' + n);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        target.classList.add('is-flash');
        setTimeout(function () { target.classList.remove('is-flash'); }, 1200);
      }
    });
  }

  function cellFromLocation() {
    var params = new URLSearchParams(window.location.search);
    var runSlug = params.get('run');
    var taskId = params.get('task');
    if (runSlug && taskId) return { run: runSlug, task: taskId };
    return null;
  }

  function fail(message, detail) {
    document.getElementById('tvTimeline').innerHTML =
      '<div class="tv-error"><strong>' + esc(message) + '</strong>' +
      (detail ? '<div class="tv-dim">' + esc(detail) + '</div>' : '') +
      '<div><a href="' + ROOT_URL + 'index.html">&larr; Back to leaderboard</a></div></div>';
    document.getElementById('tvSide').querySelector('.tv-side-inner').innerHTML = '';
  }

  function start() {
    var cell = cellFromLocation();
    if (!cell) return fail('No trace selected.', 'Expected ?run=<slug>&task=<task_id>.');

    fetch(TRACE_INDEX_URL).then(function (r) { return r.json(); }).then(function (index) {
      var run = index.runs.filter(function (r) { return r.slug === cell.run; })[0];
      var task = index.tasks.filter(function (t) { return t.id === cell.task; })[0];
      if (!run) return fail('Unknown run: ' + cell.run);
      if (!task) return fail('Unknown task: ' + cell.task);
      var score = (index.scores[run.slug] || {})[task.id];

      var baseUrl = (run.base_url ? run.base_url : (DATA_BASE_URL + run.slug + '/')) + task.id + '/';
      var trajUrl = baseUrl + task.id + '.traj.json';
      var evalUrl = baseUrl + task.id + '.eval.json';
      var tarUrl = baseUrl + 'submission.tar.gz';
      var tarUrlPointer = baseUrl + 'submission.tar.gz.url';
      var artUrl = baseUrl + 'artifacts.json';

      document.title = run.model + ' | ' + task.repo + ' | ProgramBench MoonBit';
      document.getElementById('tvCrumbs').innerHTML =
        '<a href="' + ROOT_URL + 'index.html">Leaderboard</a> <span class="tv-crumb-sep">/</span> ' +
        '<a href="' + ROOT_URL + 'run/' + esc(run.slug) + '/index.html">' + esc(run.model) + '</a> ' +
        '<span class="tv-crumb-sep">/</span> ' +
        '<a href="' + ROOT_URL + 'task/' + esc(task.id) + '/index.html">' + esc(task.repo) + '</a>';

      fetch(trajUrl).then(function (r) {
        // Trajectories are optional in upstream submissions. Keep tests and
        // artifact downloads available even when no trajectory was supplied.
        if (r.status === 404) return { messages: [], info: { exit_status: 'No trajectory supplied' } };
        if (!r.ok) throw new Error('HTTP ' + r.status + ' loading ' + trajUrl);
        return r.json();
      }).then(function (data) {
        var traj = parseTrajectory(data);
        if (!traj.instanceId) traj.instanceId = task.id;
        document.getElementById('tvSide').querySelector('.tv-side-inner').innerHTML =
          sideHtml({ traj: traj, run: run, task: task, score: score, trajUrl: trajUrl, evalUrl: evalUrl, tarUrl: tarUrl });
        renderTimeline(traj, 'focus');
        document.getElementById('tvRail').innerHTML = railHtml(traj);
        setupTabs();
        setupTimelineControls(traj);
        document.getElementById('tvPrompt').innerHTML = promptHtml(traj);

        fetch(evalUrl).then(function (r) { return r.ok ? r.json() : null; })
          .then(function (ev) { document.getElementById('tvTests').innerHTML = testsHtml(ev, ev ? null : 'not found'); })
          .catch(function (e) { document.getElementById('tvTests').innerHTML = testsHtml(null, e.message); });

        // Resolve external submission.tar.gz.url pointer (e.g. HuggingFace dataset) just like ProgramBench
        fetch(tarUrlPointer).then(function (r) { return r.ok ? r.text() : null; })
          .then(function (txt) {
            var resolved = txt && txt.trim();
            if (!resolved || !/^https?:\/\//.test(resolved)) return;
            var link = document.getElementById('tvTarball');
            if (link) {
              link.href = resolved;
              link.removeAttribute('download');
              link.target = '_blank';
              link.rel = 'noopener';
            }
          }).catch(function () {});

        fetch(artUrl).then(function (r) { return r.ok ? r.json() : null; })
          .then(function (art) {
            var resolvedTar = (art && art.download_url) ? art.download_url : tarUrl;
            var link = document.getElementById('tvTarball');
            if (link && art && art.download_url) {
              link.href = art.download_url;
              link.removeAttribute('download');
              link.target = '_blank';
              link.rel = 'noopener';
            }
            document.getElementById('tvArtifacts').innerHTML = artifactsHtml(art, resolvedTar);
          })
          .catch(function () { document.getElementById('tvArtifacts').innerHTML = '<div class="tv-note">No artifacts manifest available.</div>'; });
      }).catch(function (err) {
        fail('Could not load trajectory.', err.message);
      });
    }).catch(function (err) {
      fail('Could not load trace index.', err.message);
    });
  }

  start();
})();
