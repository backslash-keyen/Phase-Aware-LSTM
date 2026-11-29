classdef phaseAwareLSTMNotrigPhasorGC < nnet.layer.Layer & nnet.layer.Formattable
    % phaseAwareLSTMNotrigPhasorGC  (replication variant 'notrigPhasorGC', opt-in)
    %
    % Named version notrigPhasorGC (30 Nov 2026). Parent: notrigFastGC
    % (replication/variants/notrigFastGC, PR 23). One change to the model:
    %
    %   fed-back phase.  notrigFastGC feeds phi = atan2(Im c, Re c) back into
    %   the phase pre-activations, P = W2 x + Q phi + b2 (Q is 4H x H). atan2
    %   wraps at +-pi and its derivative is 1/|c|; on a synthetic task a plain
    %   lstmLayer learns (88%) notrigFastGC stays at chance and its pre-cap
    %   gradients reach 1e20. This version feeds back the unit phasor
    %       u = c / sqrt(|c|^2 + PhasorEps^2)      ([Re u; Im u], 2H values)
    %   so P = W2 x + Q [Re u; Im u] + b2, with Q now 4H x 2H (orthogonal init,
    %   one initializeOrthogonal call as before). u is continuous (no wrap),
    %   |u| <= 1, and its Jacobian is bounded by 1/PhasorEps.
    %   PhasorEps = 0.3 (30 Nov 2026, checkNotrigPhasorGC + diagPhasorTrain): with
    %   1e-6, 1e-2 or 0.1 the recurrence is chaotic from the initial weights
    %   (pre-cap gradients 1e18 to overflow at T 500, synthetic task ~71%);
    %   0.3, 1 and 3 keep them below 1 and score 97.8, 93.8 and 87.6% held-out
    %   on the synthetic phase task (lstmLayer 88.2%, notrigFastGC 50.6%).
    %   For |c| >> PhasorEps u is the unit phasor; for small |c| it is ~c/PhasorEps.
    %
    % Everything else is notrigFastGC: clip +-5 on all pre-activations,
    % rotation angle atan(P) without trig, b1 = b2 = unit-forget, h = o.*
    % tanh(max(|c|,1e-12)), the phase output-gate rows (3H+1:4H of W2, Q, b2)
    % unused, and the overflow-safe gradient cap (GradCap, default 1.25 =
    % the tuned options' GradientThreshold; Inf = off). The hiddenPhase state
    % output is still atan2(Im c, Re c) of the final memory (reported only;
    % it is no longer fed back).
    %
    % Fused GPU path (one matmul and one arrayfun kernel per step, both
    % directions) and a vectorised CPU path, hand-written backward.
    % replication/versions/checkNotrigPhasorGC.m checks it against an autodiff
    % reference of the same model (notrigPhasorRef), finite differences, the
    % cap, pre-cap gradient size and a synthetic learnability task.
    properties
        NumHiddenUnits
        OutputMode
        GradCap = 1.25
        PhasorEps = 0.3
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
        hiddenMagnitude
        hiddenPhase
        memoryReal
        memoryImaginary
    end

    methods
        function layer = phaseAwareLSTMNotrigPhasorGC(numHiddenUnits, args)
            arguments
                numHiddenUnits
                args.Name = "";
                args.OutputMode = "sequence";
                args.GradCap = 1.25;
                args.PhasorEps = 0.3;
            end
            layer.GradCap        = args.GradCap;
            layer.PhasorEps      = args.PhasorEps;
            layer.NumHiddenUnits = numHiddenUnits;
            layer.Name           = args.Name;
            layer.OutputMode     = args.OutputMode;
            layer.Description    = "Phase-Aware LSTM (unit-phasor feedback) with " + numHiddenUnits + " hidden units";
        end

        function layer = initialize(layer, layout)
            % As notrigFastGC, call for call, except Q is 4H x 2H.
            numHiddenUnits = layer.NumHiddenUnits;
            idx            = finddim(layout, "C");
            numChannels    = layout.Size(idx);
            if isempty(layer.W1), layer.W1 = initializeGlorot([4 * numHiddenUnits, numChannels]);end
            if isempty(layer.W2), layer.W2 = initializeGlorot([4 * numHiddenUnits, numChannels]);end
            if isempty(layer.U), layer.U  = initializeOrthogonal([4 * numHiddenUnits, numHiddenUnits]);end
            if isempty(layer.Q), layer.Q  = initializeOrthogonal([4 * numHiddenUnits, 2 * numHiddenUnits]);end
            if isempty(layer.b1), layer.b1 = initializeUnitForgetGate(4,numHiddenUnits);end
            if isempty(layer.b2), layer.b2 = initializeUnitForgetGate(4,numHiddenUnits);layer.b2=layer.b2*1;end
        end

        function [Y, hiddenState,hiddenPhase,memoryReal,memoryImaginary] = predict(layer, X)
            [Y, hiddenState,hiddenPhase,memoryReal,memoryImaginary] = layer.run(X, false);
        end

        function [Y, hiddenState,hiddenPhase,memoryReal,memoryImaginary,memory] = forward(layer, X)
            [Y, hiddenState,hiddenPhase,memoryReal,memoryImaginary,memory] = layer.run(X, true);
        end

        function varargout = backward(layer, X, varargin)
            % Same syntaxes as notrigFastGC:
            %   backward(layer, X, Y, dLdY, memory)
            %   backward(layer, X, Y, dLdY, dLdS1..dLdS4, memory)
            %   backward(layer, X, Y, S1..S4, dLdY, dLdS1..dLdS4, memory)
            memory = varargin{end};
            rest   = varargin(1:end-1);
            dS     = {[], [], [], []};
            switch numel(rest)
                case 2,  dLdY = rest{2};
                case 6,  dLdY = rest{2}; dS = rest(3:6);
                case 10, dLdY = rest{6}; dS = rest(7:10);
                otherwise
                    error('phaseAwareLSTMNotrigPhasorGC:backwardSyntax', ...
                          'Unexpected backward call with %d arguments.', nargin);
            end

            H  = layer.NumHiddenUnits;
            Xd = raw(stripdims(dlarray(X, 'CBT')));
            W1 = raw(layer.W1); W2 = raw(layer.W2);
            U  = raw(layer.U);  Q3 = raw(layer.Q); Q3 = Q3(1:3*H,:);
            dY = raw(stripdims(dLdY));

            if isfield(memory, 'gpu')
                out = gpuBackward(layer, X, Xd, dY, dS, memory);
                for k = numel(out)+1:nargout
                    out{k} = zeros(H, size(Xd, 2), 'like', Xd);
                end
                varargout = wrapGrads(capGradsNotrigPhasorGC(out(1:nargout), layer.GradCap), X);
                return
            end
            [C, B, T] = size(Xd, 1:3);

            Gs  = memory.G;  Ps  = memory.P;      % clipped pre-activations
            Hs  = memory.h;  Zs  = memory.u;      % [H x B x T+1], [2H x B x T+1]; slot 1 = t0
            CRs = memory.cR; CIs = memory.cI;
            epsilon = cast(1e-12, 'like', Gs);
            eps2 = cast(layer.PhasorEps^2, 'like', Gs);
            isSequence = layer.OutputMode == "sequence";

            dh  = zerosIfEmpty(dS{1}, H, B, Gs);
            dphT = zerosIfEmpty(dS{2}, H, B, Gs);  % final-state phase only (not fed back)
            dcR = zerosIfEmpty(dS{3}, H, B, Gs);
            dcI = zerosIfEmpty(dS{4}, H, B, Gs);
            du  = zeros(2*H, B, 'like', Gs);      % d(unit phasor) from the next step

            dGs = zeros(4*H, B, T, 'like', Gs);
            dPs = zeros(3*H, B, T, 'like', Gs);
            top = 1:H; bot = H+1:2*H;

            for t = T:-1:1
                if isSequence
                    dh = dh + dY(:,:,t);
                elseif t == T
                    dh = dh + dY;
                end

                G = Gs(:,:,t); P = Ps(:,:,t);
                sg = 1 ./ (1 + exp(-G));
                f  = sg(1:H,:); ig = sg(H+1:2*H,:); o = sg(3*H+1:4*H,:);
                gR = tanh(G(2*H+1:3*H,:));
                gI = tanh(P(2*H+1:3*H,:));
                Pa = P(1:2*H,:);
                c  = 1 ./ sqrt(1 + Pa.^2);
                s  = Pa .* c;

                cRp = CRs(:,:,t);  cIp = CIs(:,:,t);
                cR  = CRs(:,:,t+1); cI = CIs(:,:,t+1);
                rho2 = cR.^2 + cI.^2;
                rho  = sqrt(rho2);
                tm   = tanh(max(rho, epsilon));

                do   = dh .* tm;
                dmag = dh .* o .* (1 - tm.^2) .* (rho > epsilon);
                rinv = 1 ./ max(rho, realmin('like', rho));
                dcR = dcR + dmag .* cR .* rinv;
                dcI = dcI + dmag .* cI .* rinv;
                if t == T                               % hiddenPhase state = atan2(cI, cR)
                    r2inv = rinv.^2;
                    dcR = dcR - dphT .* cI .* r2inv;
                    dcI = dcI + dphT .* cR .* r2inv;
                end
                % u = c / n, n = sqrt(|c|^2 + eps^2): du/dc = I/n - c c' / n^3
                n   = sqrt(rho2 + eps2);
                duR = du(top,:); duI = du(bot,:);
                pr  = (cR .* duR + cI .* duI) ./ n.^3;
                dcR = dcR + duR ./ n - cR .* pr;
                dcI = dcI + duI ./ n - cI .* pr;

                m  = [f; ig];
                x  = [cRp; gR];
                y  = [cIp; gI];
                A  = m .* x;
                Bv = m .* y;
                dxN = [dcR; dcR];
                dyN = [dcI; dcI];
                dA = dxN .* c + dyN .* s;
                dB = dyN .* c - dxN .* s;
                dc = dxN .* A + dyN .* Bv;
                ds = dyN .* A - dxN .* Bv;
                dm = dA .* x + dB .* y;
                dx = dA .* m;
                dy = dB .* m;

                dPa = c.^3 .* (ds - Pa .* dc);

                dG = [dm(top,:) .* f .* (1 - f); ...
                      dm(bot,:) .* ig .* (1 - ig); ...
                      dx(bot,:) .* (1 - gR.^2); ...
                      do .* o .* (1 - o)];
                dP = [dPa; dy(bot,:) .* (1 - gI.^2)];
                dG = dG .* (abs(G) < 5);
                dP = dP .* (abs(P) < 5);

                dGs(:,:,t) = dG;
                dPs(:,:,t) = dP;

                dh  = U.'  * dG;
                du  = Q3.' * dP;
                dcR = dx(top,:);
                dcI = dy(top,:);
            end

            dG2 = reshape(dGs, 4*H, B*T);
            dP2 = reshape(dPs, 3*H, B*T);
            X2  = reshape(Xd, C, B*T);
            dW1 = dG2 * X2.';
            dW2 = [dP2 * X2.'; zeros(H, C, 'like', dP2)];
            dU  = dG2 * reshape(Hs(:,:,1:T), H, B*T).';
            dQ  = [dP2 * reshape(Zs(:,:,1:T), 2*H, B*T).'; zeros(H, 2*H, 'like', dP2)];
            db1 = sum(dG2, 2);
            db2 = [sum(dP2, 2); zeros(H, 1, 'like', dP2)];
            dX  = pagemtimes(W1.', dGs) + pagemtimes(W2(1:3*H,:).', dPs);

            if isa(X, 'dlarray') && ~isempty(dims(X))
                dX = dlarray(dX, dims(X));
            end
            out = {dX, dW1, dW2, dU, dQ, db1, db2};
            for k = numel(out)+1:nargout
                out{k} = zeros(H, B, 'like', Gs);
            end
            varargout = wrapGrads(capGradsNotrigPhasorGC(out(1:nargout), layer.GradCap), X);
        end
    end

    methods (Access = private)
        function [Y, hiddenState,hiddenPhase,memoryReal,memoryImaginary,memory] = run(layer, X, keep)
            epsilon = 1e-12;
            H  = layer.NumHiddenUnits;
            Xd = raw(stripdims(dlarray(X, 'CBT')));
            [C, B, T] = size(Xd, 1:3); %#ok<ASGLU>
            W1 = raw(layer.W1); W2 = raw(layer.W2);
            U  = raw(layer.U);  Q  = raw(layer.Q);
            b1 = raw(layer.b1); b2 = raw(layer.b2);
            W2 = W2(1:3*H,:); Q3 = Q(1:3*H,:); b2 = b2(1:3*H);   % phase output-gate rows are unused

            if isa(Xd, 'gpuArray')
                [Y, hiddenState,hiddenPhase,memoryReal,memoryImaginary,memory] = ...
                    gpuForward(layer, Xd, W1, W2, b1, b2, U, Q3, keep);
                return
            end

            isSequence = layer.OutputMode == "sequence";
            if ~isSequence && layer.OutputMode ~= "last"
                error("OutputMode must be 'sequence' or 'last'.");
            end

            WX1 = pagemtimes(W1, Xd) + b1;      % [4H x B x T]
            WX2 = pagemtimes(W2, Xd) + b2;      % [3H x B x T]
            eps2 = cast(layer.PhasorEps^2, 'like', WX1);

            h  = zeros(H, B, 'like', WX1); cR = h; cI = h;
            u  = zeros(2*H, B, 'like', WX1);    % unit phasor of c0 = 0 is 0
            if keep
                Gs  = zeros(4*H, B, T, 'like', WX1);
                Ps  = zeros(3*H, B, T, 'like', WX1);
                Hs  = zeros(H, B, T+1, 'like', WX1);
                Zs  = zeros(2*H, B, T+1, 'like', WX1);
                CRs = Hs; CIs = Hs;
            end
            if isSequence, Yd = zeros(H, B, T, 'like', WX1); end
            top = 1:H; bot = H+1:2*H;

            for t = 1:T
                G = max(min(WX1(:,:,t) + U  * h, 5), -5);
                P = max(min(WX2(:,:,t) + Q3 * u, 5), -5);

                sg = 1 ./ (1 + exp(-G));
                gR = tanh(G(2*H+1:3*H,:));
                gI = tanh(P(2*H+1:3*H,:));
                c  = 1 ./ sqrt(1 + P(1:2*H,:).^2);
                s  = P(1:2*H,:) .* c;

                m  = sg(1:2*H,:);
                x  = [cR; gR];
                y  = [cI; gI];
                A  = m .* x;
                Bv = m .* y;
                xN = A .* c - Bv .* s;
                yN = A .* s + Bv .* c;
                cR = xN(top,:) + xN(bot,:);
                cI = yN(top,:) + yN(bot,:);

                rho2 = cR.^2 + cI.^2;
                mag = max(sqrt(rho2), epsilon);
                h   = sg(3*H+1:4*H,:) .* tanh(mag);
                n   = sqrt(rho2 + eps2);
                u   = [cR ./ n; cI ./ n];

                if isSequence, Yd(:,:,t) = h; end
                if keep
                    Gs(:,:,t) = G;  Ps(:,:,t) = P;
                    Hs(:,:,t+1) = h; Zs(:,:,t+1) = u;
                    CRs(:,:,t+1) = cR; CIs(:,:,t+1) = cI;
                end
            end

            hiddenState = dlarray(h);  hiddenPhase = dlarray(atan2(cI, cR));
            memoryReal  = dlarray(cR); memoryImaginary = dlarray(cI);
            if isSequence
                Y = dlarray(Yd, 'CBT');
            else
                Y = dlarray(h, 'CB');
            end
            if keep
                memory = struct('G', Gs, 'P', Ps, 'h', Hs, 'u', Zs, 'cR', CRs, 'cI', CIs);
            else
                memory = [];
            end
        end
    end
end

function v = raw(v)
if isa(v, 'dlarray'), v = extractdata(v); end
end

function out = wrapGrads(out, X)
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

% =====================================================================
% GPU path: one fused kernel per time step
% =====================================================================
function [Y, hS, phS, cRS, cIS, memory] = gpuForward(layer, Xd, W1, W2, b1, b2, U, Q3, keep)
H = layer.NumHiddenUnits;
[C, B, T] = size(Xd, 1:3); %#ok<ASGLU>
Wst = [W1; W2];                                   % [7H x C]: f i g o | theta_f theta_i g_im
bst = [b1; b2];
R   = [U, zeros(4*H, 2*H, 'like', U); zeros(3*H, H, 'like', U), Q3];   % [7H x 3H] on [h; Re u; Im u]
WX  = pagemtimes(Wst, Xd) + bst;                  % [7H x B x T]
eps2 = cast(layer.PhasorEps^2, 'like', WX);

z  = zeros(3*H, B, 'like', WX);                   % [h; Re u; Im u]
cc = zeros(2*H, B, 'like', WX);                   % [Re; Im] memory
Zs = cell(1, T+1); CCs = cell(1, T+1); Ms = cell(1, T);
Zs{1} = z; CCs{1} = cc;
I2 = reshape(gpuArray(1:2*H*B), 2*H, B);
for t = 1:T
    M = R * z;
    [hp, cc] = fusedForwardStep(I2, M, WX, cc, t, H, B);
    n  = sqrt(cc(1:H,:).^2 + cc(H+1:end,:).^2 + eps2);
    z  = [hp(1:H,:); cc ./ [n; n]];
    Zs{t+1} = z; CCs{t+1} = cc;
    if keep, Ms{t} = M; end
end
Z = cat(3, Zs{:});                                % [3H x B x T+1]
if layer.OutputMode == "sequence"
    Y = dlarray(Z(1:H,:,2:end), 'CBT');
else
    Y = dlarray(z(1:H,:), 'CB');
end
hS  = dlarray(hp(1:H,:));    phS = dlarray(hp(H+1:end,:));
cRS = dlarray(cc(1:H,:));    cIS = dlarray(cc(H+1:end,:));
if keep
    memory = struct('gpu', true, 'WX', WX, 'M', {Ms}, 'Z', Z, 'CC', cat(3, CCs{:}), 'R', R, 'Wst', Wst);
else
    memory = [];
end
end

function [hp, cc] = fusedForwardStep(I2, M, WX, ccPrev, t, H, B)
% As notrigFastGC: rows 1..H give h and Re(c), rows H+1..2H give
% atan2 phase (state output only) and Im(c).
epsilon = 1e-12;
H7 = 7*H; H2 = 2*H;
wOff = (t-1)*H7*B;
[hp, cc] = arrayfun(@kernel, I2);
    function [o1, o2] = kernel(r)
        rr = r - 1;
        j  = mod(rr, H2) + 1;
        b  = floor(rr / H2);
        u  = j;
        if j > H, u = j - H; end
        base = b*H7 + u;
        wb   = wOff + base;
        zf = min(max(WX(wb)       + M(base),       -5), 5);
        zi = min(max(WX(wb + H)   + M(base + H),   -5), 5);
        zg = min(max(WX(wb + 2*H) + M(base + 2*H), -5), 5);
        zo = min(max(WX(wb + 3*H) + M(base + 3*H), -5), 5);
        pf = min(max(WX(wb + 4*H) + M(base + 4*H), -5), 5);
        pn = min(max(WX(wb + 5*H) + M(base + 5*H), -5), 5);
        pg = min(max(WX(wb + 6*H) + M(base + 6*H), -5), 5);
        f  = 1 / (1 + exp(-zf));
        ig = 1 / (1 + exp(-zi));
        o  = 1 / (1 + exp(-zo));
        gR = tanh(zg);
        gI = tanh(pg);
        cf = 1 / sqrt(1 + pf * pf);  sf = pf * cf;
        cn = 1 / sqrt(1 + pn * pn);  sn = pn * cn;
        cb  = b*H2 + u;
        cRp = ccPrev(cb);
        cIp = ccPrev(cb + H);
        A1 = f * cRp; B1 = f * cIp; A2 = ig * gR; B2 = ig * gI;
        cR = (A1 * cf - B1 * sf) + (A2 * cn - B2 * sn);
        cI = (A1 * sf + B1 * cf) + (A2 * sn + B2 * cn);
        mag = max(sqrt(cR * cR + cI * cI), epsilon);
        if j <= H
            o1 = o * tanh(mag);
            o2 = cR;
        else
            o1 = atan2(cI, cR);
            o2 = cI;
        end
    end
end

function out = gpuBackward(layer, X, Xd, dY, dS, memory)
H = layer.NumHiddenUnits;
[C, B, T] = size(Xd, 1:3);
WX = memory.WX; Ms = memory.M; Z = memory.Z; CC = memory.CC; R = memory.R; Wst = memory.Wst;
isSequence = layer.OutputMode == "sequence";
eps2 = cast(layer.PhasorEps^2, 'like', WX);

zz = zeros(H, B, 'like', WX);
s = cell(1, 4);
for k = 1:4
    if isempty(dS{k}), s{k} = zz; else, s{k} = raw(stripdims(dlarray(dS{k}))); end
end
dz  = [s{1}; zz; zz];                             % d[h; Re u; Im u] flowing into step T
dphT = s{2};                                      % final atan2 phase state
dcp = zeros(7*H, B, 'like', WX);                  % rows 1..H dRe(c), H+1..2H dIm(c)
dcp(1:H,:) = s{3}; dcp(H+1:2*H,:) = s{4};

I7 = reshape(gpuArray(1:7*H*B), 7*H, B);
dSs = cell(1, T);
Rt  = R.';
for t = T:-1:1
    if isSequence
        yOff = (t-1)*H*B; yOn = 1;
    else
        yOff = 0; yOn = double(t == T);
    end
    phOn = double(t == T);
    [dSt, dcp] = fusedBackwardStep(I7, Ms{t}, WX, CC, dY, dz, dphT, dcp, t, H, B, yOff, yOn, phOn, eps2);
    dSs{t} = dSt;
    dz = Rt * dSt;
end
dSall = cat(3, dSs{:});                           % [7H x B x T]
dS2   = reshape(dSall, 7*H, B*T);
X2    = reshape(Xd, C, B*T);
dWst  = dS2 * X2.';
dbst  = sum(dS2, 2);
hPrev = reshape(Z(1:H,:,1:T),     H,   B*T);
uPrev = reshape(Z(H+1:3*H,:,1:T), 2*H, B*T);
dW1 = dWst(1:4*H,:);
dW2 = [dWst(4*H+1:end,:); zeros(H, C, 'like', dWst)];
dU  = dS2(1:4*H,:) * hPrev.';
dQ  = [dS2(4*H+1:end,:) * uPrev.'; zeros(H, 2*H, 'like', dWst)];
db1 = dbst(1:4*H);
db2 = [dbst(4*H+1:end); zeros(H, 1, 'like', dWst)];
dX  = pagemtimes(Wst.', dSall);
if isa(X, 'dlarray') && ~isempty(dims(X))
    dX = dlarray(dX, dims(X));
end
out = {dX, dW1, dW2, dU, dQ, db1, db2};
end

function [dSt, dcpOut] = fusedBackwardStep(I7, M, WX, CC, dY, dz, dphT, dcp, t, H, B, yOff, yOn, phOn, eps2)
% Chain rule of one time step (notrigFastGC's kernel with the unit-phasor
% feedback): element r of the [7H x B] output is the gradient of
% pre-activation row k (f i g o theta_f theta_i g_im) of unit u; the second
% output carries dRe/dIm of the previous memory in rows 1..2H.
epsilon = 1e-12;
H7 = 7*H; H2 = 2*H; H3 = 3*H;
wOff  = (t-1)*H7*B;
cPrev = (t-1)*H2*B;
cNow  = t*H2*B;
[dSt, dcpOut] = arrayfun(@kernel, I7);
    function [v, v2] = kernel(r)
        rr  = r - 1;
        row = mod(rr, H7) + 1;
        b   = floor(rr / H7);
        k   = floor((row - 1) / H) + 1;
        u   = row - (k - 1)*H;
        base = b*H7 + u;
        wb   = wOff + base;
        qf = WX(wb)       + M(base);
        qi = WX(wb + H)   + M(base + H);
        qg = WX(wb + 2*H) + M(base + 2*H);
        qo = WX(wb + 3*H) + M(base + 3*H);
        qpf = WX(wb + 4*H) + M(base + 4*H);
        qpn = WX(wb + 5*H) + M(base + 5*H);
        qpg = WX(wb + 6*H) + M(base + 6*H);
        f  = 1 / (1 + exp(-min(max(qf, -5), 5)));
        ig = 1 / (1 + exp(-min(max(qi, -5), 5)));
        o  = 1 / (1 + exp(-min(max(qo, -5), 5)));
        gR = tanh(min(max(qg, -5), 5));
        gI = tanh(min(max(qpg, -5), 5));
        pf = min(max(qpf, -5), 5);  cf = 1 / sqrt(1 + pf * pf);  sf = pf * cf;
        pn = min(max(qpn, -5), 5);  cn = 1 / sqrt(1 + pn * pn);  sn = pn * cn;
        cRp = CC(cPrev + b*H2 + u);
        cIp = CC(cPrev + b*H2 + H + u);
        cR  = CC(cNow  + b*H2 + u);
        cI  = CC(cNow  + b*H2 + H + u);
        A1 = f * cRp; B1 = f * cIp; A2 = ig * gR; B2 = ig * gI;

        dh  = dz(b*H3 + u) + yOn * dY(yOff + b*H + u);
        duR = dz(b*H3 + H + u);
        duI = dz(b*H3 + 2*H + u);
        dph = phOn * dphT(b*H + u);
        dcR = dcp(b*H7 + u);
        dcI = dcp(b*H7 + H + u);

        rho2 = cR * cR + cI * cI;
        rho  = sqrt(rho2);
        tm   = tanh(max(rho, epsilon));
        dout = dh * tm;
        dmag = dh * o * (1 - tm * tm);
        if rho <= epsilon, dmag = 0 * dmag; end
        rinv = 1 / max(rho, 1e-30);
        r2   = rinv * rinv;
        nn   = sqrt(rho2 + eps2);
        pr   = (cR * duR + cI * duI) / (nn * nn * nn);
        dcR = dcR + dmag * cR * rinv - dph * cI * r2 + duR / nn - cR * pr;
        dcI = dcI + dmag * cI * rinv + dph * cR * r2 + duI / nn - cI * pr;

        dA1 = dcR * cf + dcI * sf;  dB1 = dcI * cf - dcR * sf;
        dA2 = dcR * cn + dcI * sn;  dB2 = dcI * cn - dcR * sn;

        v2 = 0 * dcR;
        if k == 1
            v  = (dA1 * cRp + dB1 * cIp) * f * (1 - f);  q = qf;
            v2 = dA1 * f;
        elseif k == 2
            v  = (dA2 * gR + dB2 * gI) * ig * (1 - ig);  q = qi;
            v2 = dB1 * f;
        elseif k == 3
            v  = dA2 * ig * (1 - gR * gR);  q = qg;
        elseif k == 4
            v  = dout * o * (1 - o);        q = qo;
        elseif k == 5
            dc1 = dcR * A1 + dcI * B1;  ds1 = dcI * A1 - dcR * B1;
            v   = cf * cf * cf * (ds1 - pf * dc1);  q = qpf;
        elseif k == 6
            dc2 = dcR * A2 + dcI * B2;  ds2 = dcI * A2 - dcR * B2;
            v   = cn * cn * cn * (ds2 - pn * dc2);  q = qpn;
        else
            v  = dB2 * ig * (1 - gI * gI);  q = qpg;
        end
        if abs(q) >= 5, v = 0 * v; end
    end
end
