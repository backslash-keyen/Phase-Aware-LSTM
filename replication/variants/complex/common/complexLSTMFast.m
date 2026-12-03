classdef complexLSTMFast < nnet.layer.Layer & nnet.layer.Formattable
    % Fused complexLSTM (the Nov 2025 Complex-LSTM of complexBase) with a hand-written
    % forward and backward, for speed. Same maths, learnables, states, init and IO
    % contract as complexLSTM.m (rows [f; i; g; o], real input, x_imag = 0):
    %   Ar = W1*x + b1 + U*hr - Q*hi;   Ai = W2*x + b2 + Q*hr + U*hi
    %   f, i, o = sigmoid(Ar rows);  gr = tanh(Ar g-row), gi = tanh(Ai g-row)
    %   cr = f.*cr + i.*gr;  ci = f.*ci + i.*gi;  hr = o.*tanh(cr);  hi = o.*tanh(ci)
    %   y = sqrt(hr.^2 + hi.^2)
    % The two recurrent products are one stacked product P*[hr; hi], P = [U -Q; Q U].
    % On the GPU each time step is one fused arrayfun kernel (forward and backward);
    % on the CPU the same step is vectorised. Backward is BPTT from stored states.

    properties
        NumHiddenUnits
        OutputMode
    end

    properties (Learnable)
        W1
        W2
        U
        Q
        b1
        b2
    end

    properties (State)
        memoryReal
        memoryImaginary
        hiddenReal
        hiddenImag
    end

    methods
        function layer = complexLSTMFast(numHiddenUnits, args)
            arguments
                numHiddenUnits (1,1) {mustBeInteger,mustBePositive}
                args.Name (1,1) string = ""
                args.OutputMode (1,1) string = "sequence"
            end
            layer.NumHiddenUnits = numHiddenUnits;
            layer.Name = args.Name;
            layer.OutputMode = args.OutputMode;
            layer.Description = "Complex LSTM fused (" + numHiddenUnits + " units)";
        end

        function layer = initialize(layer, layout)
            % identical to complexLSTM.initialize (same random draws in the same order)
            C = layout.Size(finddim(layout, "C"));
            H = layer.NumHiddenUnits;
            if isempty(layer.W1), layer.W1 = initializeGlorot([4*H, C]); end
            if isempty(layer.W2), layer.W2 = initializeGlorot([4*H, C]); end
            if isempty(layer.U),  layer.U  = initializeOrthogonal([4*H, H]); end
            if isempty(layer.Q),  layer.Q  = initializeOrthogonal([4*H, H]); end
            if isempty(layer.b1), layer.b1 = initializeUnitForgetGate(4, H); end
            if isempty(layer.b2), layer.b2 = zeros(4*H, 1, 'like', layer.W1); end
            if isempty(layer.memoryReal),      layer.memoryReal      = zeros(H,1,'like',layer.W1); end
            if isempty(layer.memoryImaginary), layer.memoryImaginary = zeros(H,1,'like',layer.W1); end
            if isempty(layer.hiddenReal),      layer.hiddenReal      = zeros(H,1,'like',layer.W1); end
            if isempty(layer.hiddenImag),      layer.hiddenImag      = zeros(H,1,'like',layer.W1); end
            if canUseGPU
                p = {'W1','W2','U','Q','b1','b2','memoryReal','memoryImaginary','hiddenReal','hiddenImag'};
                for k = 1:numel(p)
                    if ~isa(layer.(p{k}), 'gpuArray'), layer.(p{k}) = gpuArray(layer.(p{k})); end
                end
            end
        end

        function [Y, s1, s2, s3, s4] = predict(layer, X)
            [Y, s1, s2, s3, s4] = layer.run(X, false);
        end

        function [Y, s1, s2, s3, s4, memory] = forward(layer, X)
            [Y, s1, s2, s3, s4, memory] = layer.run(X, true);
        end

        function varargout = backward(layer, X, varargin)
            % backward(layer, X, Y, dLdY, memory)
            % backward(layer, X, Y, dLdY, dLdS1..dLdS4, memory)
            % backward(layer, X, Y, S1..S4, dLdY, dLdS1..dLdS4, memory)
            % Returns dLdX, dW1, dW2, dU, dQ, db1, db2, then zeros for any state inputs.
            % The state outputs are (hr, hi, cr, ci), in complexLSTM's output order.
            memory = varargin{end};
            rest   = varargin(1:end-1);
            dS     = {[], [], [], []};
            switch numel(rest)
                case 2,  dLdY = rest{2};
                case 6,  dLdY = rest{2}; dS = rest(3:6);
                case 10, dLdY = rest{6}; dS = rest(7:10);
                otherwise
                    error('complexLSTMFast:backwardSyntax', 'Unexpected backward call with %d arguments.', nargin);
            end
            H  = layer.NumHiddenUnits;
            Xd = raw(stripdims(dlarray(X, 'CBT')));
            [C, B, T] = size(Xd, 1:3);
            HH = memory.HH;                               % [2H B T+1], [hr; hi]
            dYr = raw(stripdims(dLdY));
            if layer.OutputMode == "sequence"
                dY = dYr;
            else
                dY = zeros(H, B, T, 'like', HH);
                dY(:,:,T) = dYr(:,:,1);
            end
            dhr = zerosIfEmpty(dS{1}, H, B, HH);
            dhi = zerosIfEmpty(dS{2}, H, B, HH);
            dcr = zerosIfEmpty(dS{3}, H, B, HH);
            dci = zerosIfEmpty(dS{4}, H, B, HH);
            Pt = memory.P.';
            dAs = cell(1, T);
            z = zeros(H, B, 'like', HH);
            gpu = isa(HH, 'gpuArray');
            if gpu, I1 = reshape(gpuArray(1:H*B), H, B); end
            for t = T:-1:1
                if gpu
                    [af, ai, ag, ao, bg, dcr, dci] = fusedBackwardStep(I1, memory.WX, memory.M{t}, ...
                        memory.CR, memory.CI, dY, dhr, dhi, dcr, dci, t, H, B);
                else
                    [af, ai, ag, ao, bg, dcr, dci] = backwardStep(memory.WX(:,:,t) + memory.M{t}, ...
                        memory.CR(:,:,t), memory.CI(:,:,t), dY(:,:,t), dhr, dhi, dcr, dci, H);
                end
                dA = [af; ai; ag; ao; z; z; bg; z];       % [8H B]
                dAs{t} = dA;
                dh = Pt * dA;                             % [2H B]
                dhr = dh(1:H, :); dhi = dh(H+1:end, :);
            end
            dA2 = reshape(cat(3, dAs{:}), 8*H, B*T);
            dWW = dA2 * reshape(Xd, C, B*T).';            % [8H C]
            dP  = dA2 * reshape(HH(:,:,1:T), 2*H, B*T).'; % [8H 2H]
            dbb = sum(dA2, 2);
            r1 = 1:4*H; r2 = 4*H+1:8*H; c1 = 1:H; c2 = H+1:2*H;
            dU = dP(r1, c1) + dP(r2, c2);
            dQ = dP(r2, c1) - dP(r1, c2);
            WW = [raw(layer.W1); raw(layer.W2)];
            dX = pagemtimes(WW.', reshape(dA2, 8*H, B, T));
            out = {dX, dWW(r1,:), dWW(r2,:), dU, dQ, dbb(r1), dbb(r2)};
            for q = numel(out)+1:nargout
                out{q} = zeros(H, B, 'like', HH);
            end
            varargout = wrapGrads(out(1:nargout), X);
        end
    end

    methods (Access = private)
        function [Y, s1, s2, s3, s4, memory] = run(layer, X, keep)
            H  = layer.NumHiddenUnits;
            Xd = raw(stripdims(dlarray(X, 'CBT')));
            [~, B, T] = size(Xd, 1:3);
            W1 = raw(layer.W1); W2 = raw(layer.W2); U = raw(layer.U); Q = raw(layer.Q);
            WX = cat(1, pagemtimes(W1, Xd) + raw(layer.b1), pagemtimes(W2, Xd) + raw(layer.b2)); % [8H B T]
            P  = [U, -Q; Q, U];                           % [8H 2H]
            gpu = isa(WX, 'gpuArray');
            if gpu, I1 = reshape(gpuArray(1:H*B), H, B); end
            hr = zeros(H, B, 'like', WX); hi = hr; cr = hr; ci = hr;
            Hc = cell(1, T+1); CRc = cell(1, T+1); CIc = cell(1, T+1); Ms = cell(1, T); Yc = cell(1, T);
            Hc{1} = [hr; hi]; CRc{1} = cr; CIc{1} = ci;
            for t = 1:T
                M = P * Hc{t};                            % [8H B]
                if gpu
                    [hr, hi, cr, ci, y] = fusedForwardStep(I1, WX, M, cr, ci, t, H);
                else
                    [hr, hi, cr, ci, y] = forwardStep(WX(:,:,t) + M, cr, ci, H);
                end
                Hc{t+1} = [hr; hi]; CRc{t+1} = cr; CIc{t+1} = ci; Yc{t} = y;
                if keep, Ms{t} = M; end
            end
            if layer.OutputMode == "sequence"
                Y = dlarray(cat(3, Yc{:}), 'CBT');
            else
                Y = dlarray(Yc{T}, 'CBT');
            end
            s1 = dlarray(hr); s2 = dlarray(hi); s3 = dlarray(cr); s4 = dlarray(ci);
            if keep
                memory = struct('WX', WX, 'P', P, 'M', {Ms}, 'HH', cat(3, Hc{:}), ...
                    'CR', cat(3, CRc{:}), 'CI', cat(3, CIc{:}));
            else
                memory = [];
            end
        end
    end
end

% =====================================================================
% CPU step (vectorised); A = WX(:,:,t) + P*[hr; hi], [8H B]
% =====================================================================
function [hr, hi, cr, ci, y] = forwardStep(A, cr, ci, H)
f  = sigmoid1(A(1:H,:));       ig = sigmoid1(A(H+1:2*H,:));
gr = tanh(A(2*H+1:3*H,:));     o  = sigmoid1(A(3*H+1:4*H,:));
gi = tanh(A(6*H+1:7*H,:));
cr = f .* cr + ig .* gr;
ci = f .* ci + ig .* gi;
hr = o .* tanh(cr);
hi = o .* tanh(ci);
y  = sqrt(hr.^2 + hi.^2);
end

function [af, ai, ag, ao, bg, dcrN, dciN] = backwardStep(A, crp, cip, dy, dhr, dhi, dcr, dci, H)
f  = sigmoid1(A(1:H,:));       ig = sigmoid1(A(H+1:2*H,:));
gr = tanh(A(2*H+1:3*H,:));     o  = sigmoid1(A(3*H+1:4*H,:));
gi = tanh(A(6*H+1:7*H,:));
cr = f .* crp + ig .* gr;      ci = f .* cip + ig .* gi;
tr = tanh(cr);                 ti = tanh(ci);
hr = o .* tr;                  hi = o .* ti;
y  = sqrt(hr.^2 + hi.^2);
dhr = dhr + dy .* hr ./ y;
dhi = dhi + dy .* hi ./ y;
dcr = dcr + dhr .* o .* (1 - tr.^2);
dci = dci + dhi .* o .* (1 - ti.^2);
af = (dcr .* crp + dci .* cip) .* f .* (1 - f);
ai = (dcr .* gr + dci .* gi) .* ig .* (1 - ig);
ag = dcr .* ig .* (1 - gr.^2);
bg = dci .* ig .* (1 - gi.^2);
ao = (dhr .* tr + dhi .* ti) .* o .* (1 - o);
dcrN = dcr .* f;
dciN = dci .* f;
end

% =====================================================================
% GPU path: one fused arrayfun kernel per time step (plus the P*[hr; hi] product)
% thread r = unit u, batch column b
% =====================================================================
function [hro, hio, cro, cio, yo] = fusedForwardStep(I1, WX, M, crP, ciP, t, H)
H8 = 8*H;
wOff = (t-1) * H8 * size(I1, 2);
[hro, hio, cro, cio, yo] = arrayfun(@kernel, I1);
    function [hr, hi, cr, ci, y] = kernel(r)
        rr = r - 1;
        u  = mod(rr, H) + 1;
        b  = floor(rr / H);
        base = b*H8 + u;
        wb   = wOff + base;
        f  = 1 / (1 + exp(-(WX(wb)       + M(base))));
        ig = 1 / (1 + exp(-(WX(wb + H)   + M(base + H))));
        gr = tanh(WX(wb + 2*H) + M(base + 2*H));
        o  = 1 / (1 + exp(-(WX(wb + 3*H) + M(base + 3*H))));
        gi = tanh(WX(wb + 6*H) + M(base + 6*H));
        cr = f * crP(r) + ig * gr;
        ci = f * ciP(r) + ig * gi;
        hr = o * tanh(cr);
        hi = o * tanh(ci);
        y  = sqrt(hr * hr + hi * hi);
    end
end

function [af, ai, ag, ao, bg, dcrN, dciN] = fusedBackwardStep(I1, WX, M, CR, CI, dY, dhrC, dhiC, dcrC, dciC, t, H, B)
H8 = 8*H;
wOff = (t-1) * H8 * B;
sOff = (t-1) * H * B;                                % CR/CI slot t = state before step t; dY slot t
[af, ai, ag, ao, bg, dcrN, dciN] = arrayfun(@kernel, I1);
    function [kf, ki, kg, ko, lg, dcro, dcio] = kernel(r)
        rr = r - 1;
        u  = mod(rr, H) + 1;
        b  = floor(rr / H);
        base = b*H8 + u;
        wb   = wOff + base;
        f  = 1 / (1 + exp(-(WX(wb)       + M(base))));
        ig = 1 / (1 + exp(-(WX(wb + H)   + M(base + H))));
        gr = tanh(WX(wb + 2*H) + M(base + 2*H));
        o  = 1 / (1 + exp(-(WX(wb + 3*H) + M(base + 3*H))));
        gi = tanh(WX(wb + 6*H) + M(base + 6*H));
        crp = CR(sOff + r); cip = CI(sOff + r);
        cr = f * crp + ig * gr;  ci = f * cip + ig * gi;
        tr = tanh(cr);           ti = tanh(ci);
        hr = o * tr;             hi = o * ti;
        y  = sqrt(hr * hr + hi * hi);
        dy = dY(sOff + r);
        dhr = dhrC(r) + dy * hr / y;
        dhi = dhiC(r) + dy * hi / y;
        dcr = dcrC(r) + dhr * o * (1 - tr * tr);
        dci = dciC(r) + dhi * o * (1 - ti * ti);
        kf = (dcr * crp + dci * cip) * f * (1 - f);
        ki = (dcr * gr + dci * gi) * ig * (1 - ig);
        kg = dcr * ig * (1 - gr * gr);
        lg = dci * ig * (1 - gi * gi);
        ko = (dhr * tr + dhi * ti) * o * (1 - o);
        dcro = dcr * f;
        dcio = dci * f;
    end
end

function y = sigmoid1(x)
y = 1 ./ (1 + exp(-x));
end

function v = raw(v)
if isa(v, 'dlarray'), v = extractdata(v); end
end

function out = wrapGrads(out, X)
% trainNetwork's legacy custom-layer path calls extractdata on every output of
% backward(), so return dlarrays; dLdX keeps the format of X.
for k = 1:numel(out)
    if isa(out{k}, 'dlarray'), continue; end
    if k == 1 && isa(X, 'dlarray') && ~isempty(dims(X))
        out{k} = dlarray(out{k}, dims(X));
    else
        out{k} = dlarray(out{k});
    end
end
end

function z = zerosIfEmpty(v, H, B, likeThis)
if isempty(v)
    z = zeros(H, B, 'like', likeThis);
else
    z = raw(stripdims(dlarray(v)));
end
end
