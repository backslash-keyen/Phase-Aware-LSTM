classdef phaseAwareLSTMHalfAngFastGC < nnet.layer.Layer & nnet.layer.Formattable
    % phaseAwareLSTMHalfAngFastGC  (replication variant 'halfAngFastGC', opt-in)
    %
    % Named version halfAngFastGC (30 Nov 2026). FAST (fused) port of
    % Keyen's tan-half-angle layer, L:\plstm\helperLibrary\modelframe\
    % phaseAwareLSTM_halfAng.m (6 Nov 2025; verbatim copy in
    % replication/versions/originals/26_halfAng), built like named version
    % notrigFastGC (replication/variants/notrigFastGC): one matmul and one GPU
    % arrayfun kernel per step forward, one kernel and one matmul per step
    % backward, hand-written gradients, CPU runs the same maths vectorised,
    % and the overflow-safe gradient cap (Fix A) built in.
    %
    % Same model as the original, operation for operation:
    %   pre-activations clipped at +-20 (gates G and phase P)
    %   rotation angle via the tan-half-angle (Weierstrass) form
    %       t = tanh(P/2), D = 1 + t^2 + 1e-9
    %       c0 = (1-t^2)/D, s0 = 2t/D, r = sqrt(c0^2 + s0^2 + 1e-9)
    %       cos = c0/r, sin = s0/r       (the original's epsilons kept)
    %     (without the epsilons cos = sech(P), sin = tanh(P): the angle is
    %      the Gudermannian of P and never reaches pi/2)
    %   b1 = unit-forget with rows 2H:end zeroed (the original's quirk: row 2H,
    %        the last forget unit, starts at 0)
    %   memory carried, h = o.*tanh(max(|c|,1e-12)), fed-back phase atan2
    %   the phase output-gate rows (3H+1:4H of W2, Q, b2) are unused, as in
    %   the original (their gradients are zero)
    %
    % ONE intended change from the original: the phase bias. The original
    % sets b2 = 0. Here b2 = initializeUnitForgetGate(4,H) * PhaseBias, the
    % pattern Keyen's ver5 / piInput layers use (bias on the input-rotation
    % rows H+1:2H only). Default PhaseBias = pi/4 (Keyen's 'small start'):
    % angle gd(pi/4) = 41 deg with 75% of the angle slope (sech), where pi/2
    % gives 66 deg with 40%. PhaseBias = 0 is the original's init.
    %
    % Gradient cap (as notrigFastGC): backward() rescales every learnable
    % gradient, in double, to L2 norm <= GradCap (default 1.25 = the tuned
    % options' GradientThreshold), and zeroes a non-finite one. GradCap = Inf
    % switches it off. dL/dX is never capped.
    % replication/versions/checkHalfAngFastGC.m compares it with the original.
    properties
        NumHiddenUnits
        OutputMode
        GradCap = 1.25
        PhaseBias = pi/4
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
        function layer = phaseAwareLSTMHalfAngFastGC(numHiddenUnits, args)
            arguments
                numHiddenUnits
                args.Name = "";
                args.OutputMode = "sequence";
                args.GradCap = 1.25;
                args.PhaseBias = pi/4;
            end
            layer.GradCap        = args.GradCap;
            layer.PhaseBias      = args.PhaseBias;
            layer.NumHiddenUnits = numHiddenUnits;
            layer.Name           = args.Name;
            layer.OutputMode     = args.OutputMode;
            layer.Description    = "Phase-Aware LSTM (half-angle) with " + numHiddenUnits + " hidden units";
        end

        function layer = initialize(layer, layout)
            % As the original, call for call (same RNG draws); b2 times PhaseBias.
            numHiddenUnits = layer.NumHiddenUnits;
            idx            = finddim(layout, "C");
            numChannels    = layout.Size(idx);
            if isempty(layer.W1), layer.W1 = initializeGlorot([4 * numHiddenUnits, numChannels]);end
            if isempty(layer.W2), layer.W2 = initializeGlorot([4 * numHiddenUnits, numChannels]);end
            if isempty(layer.U), layer.U  = initializeOrthogonal([4 * numHiddenUnits, numHiddenUnits]);end
            if isempty(layer.Q), layer.Q  = initializeOrthogonal([4 * numHiddenUnits, numHiddenUnits]);end
            if isempty(layer.b1), layer.b1 = initializeUnitForgetGate(4,numHiddenUnits);layer.b1(2*numHiddenUnits:end,:) = layer.b1(2*numHiddenUnits:end,:)*0;end   % as phaseAwareLSTM_halfAng (6 Nov 2025)
            if isempty(layer.b2), layer.b2 = initializeUnitForgetGate(4,numHiddenUnits);layer.b2 = layer.b2*layer.PhaseBias;end   % original: *0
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
                    error('phaseAwareLSTMHalfAngFastGC:backwardSyntax', ...
                          'Unexpected backward call with %d arguments.', nargin);
            end

            H  = layer.NumHiddenUnits;
            Xd = raw(stripdims(dlarray(X, 'CBT')));
            W1 = raw(layer.W1); W2 = raw(layer.W2);
            U  = raw(layer.U);  Q3 = raw(layer.Q); Q3 = Q3(1:3*H,:);
            dY = raw(stripdims(dLdY));

            if isfield(memory, 'gpu')
                out = gpuBackward(layer, X, Xd, W1, W2, U, Q3, dY, dS, memory);
                for k = numel(out)+1:nargout
                    out{k} = zeros(H, size(Xd, 2), 'like', Xd);
                end
                varargout = wrapGrads(capGradsHalfAngGC(out(1:nargout), layer.GradCap), X);
                return
            end
            [C, B, T] = size(Xd, 1:3);

            Gs  = memory.G;  Ps  = memory.P;      % clipped pre-activations
            Hs  = memory.h;  Phs = memory.ph;     % [H x B x T+1], slot 1 = t0
            CRs = memory.cR; CIs = memory.cI;
            epsilon = cast(1e-12, 'like', Gs);
            isSequence = layer.OutputMode == "sequence";

            dh  = zerosIfEmpty(dS{1}, H, B, Gs);
            dph = zerosIfEmpty(dS{2}, H, B, Gs);
            dcR = zerosIfEmpty(dS{3}, H, B, Gs);
            dcI = zerosIfEmpty(dS{4}, H, B, Gs);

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
                sg = 1 ./ (1 + exp(-G));                 % f i . o (row 3 unused)
                f  = sg(1:H,:); ig = sg(H+1:2*H,:); o = sg(3*H+1:4*H,:);
                gR = tanh(G(2*H+1:3*H,:));
                gI = tanh(P(2*H+1:3*H,:));
                [c, s, tt, t2, D, c0, s0, r] = halfAngle(P(1:2*H,:));

                cRp = CRs(:,:,t);  cIp = CIs(:,:,t);     % memory before step t
                cR  = CRs(:,:,t+1); cI = CIs(:,:,t+1);   % memory after step t
                rho  = sqrt(cR.^2 + cI.^2);
                tm   = tanh(max(rho, epsilon));

                % h = o .* tanh(max(|c|, eps)),  phase = atan2(cI, cR)
                do   = dh .* tm;
                dmag = dh .* o .* (1 - tm.^2) .* (rho > epsilon);
                rinv = 1 ./ max(rho, realmin('like', rho));
                r2inv = rinv.^2;
                dcR = dcR + dmag .* cR .* rinv - dph .* cI .* r2inv;
                dcI = dcI + dmag .* cI .* rinv + dph .* cR .* r2inv;

                % cR = xN(top)+xN(bot), xN = A.*c - B.*s, yN = A.*s + B.*c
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

                dPa = halfAngleBack(dc, ds, tt, t2, D, c0, s0, r);

                dG = [dm(top,:) .* f .* (1 - f); ...
                      dm(bot,:) .* ig .* (1 - ig); ...
                      dx(bot,:) .* (1 - gR.^2); ...
                      do .* o .* (1 - o)];
                dP = [dPa; dy(bot,:) .* (1 - gI.^2)];
                dG = dG .* (abs(G) < 20);              % clip at +-20
                dP = dP .* (abs(P) < 20);

                dGs(:,:,t) = dG;
                dPs(:,:,t) = dP;

                dh  = U.'  * dG;
                dph = Q3.' * dP;
                dcR = dx(top,:);
                dcI = dy(top,:);
            end

            dG2 = reshape(dGs, 4*H, B*T);
            dP2 = reshape(dPs, 3*H, B*T);
            X2  = reshape(Xd, C, B*T);
            dW1 = dG2 * X2.';
            dW2 = [dP2 * X2.'; zeros(H, C, 'like', dP2)];
            dU  = dG2 * reshape(Hs(:,:,1:T),  H, B*T).';
            dQ  = [dP2 * reshape(Phs(:,:,1:T), H, B*T).'; zeros(H, H, 'like', dP2)];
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
            varargout = wrapGrads(capGradsHalfAngGC(out(1:nargout), layer.GradCap), X);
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

            h  = zeros(H, B, 'like', WX1); ph = h; cR = h; cI = h;
            if keep
                Gs  = zeros(4*H, B, T, 'like', WX1);
                Ps  = zeros(3*H, B, T, 'like', WX1);
                Hs  = zeros(H, B, T+1, 'like', WX1);
                Phs = Hs; CRs = Hs; CIs = Hs;
            end
            if isSequence, Yd = zeros(H, B, T, 'like', WX1); end
            top = 1:H; bot = H+1:2*H;

            for t = 1:T
                G = max(min(WX1(:,:,t) + U  * h,  20), -20);
                P = max(min(WX2(:,:,t) + Q3 * ph, 20), -20);

                sg = 1 ./ (1 + exp(-G));
                gR = tanh(G(2*H+1:3*H,:));
                gI = tanh(P(2*H+1:3*H,:));
                [c, s] = halfAngle(P(1:2*H,:));

                m  = sg(1:2*H,:);
                x  = [cR; gR];
                y  = [cI; gI];
                A  = m .* x;
                Bv = m .* y;
                xN = A .* c - Bv .* s;
                yN = A .* s + Bv .* c;
                cR = xN(top,:) + xN(bot,:);
                cI = yN(top,:) + yN(bot,:);

                mag = max(sqrt(cR.^2 + cI.^2), epsilon);
                h   = sg(3*H+1:4*H,:) .* tanh(mag);
                ph  = atan2(cI, cR);

                if isSequence, Yd(:,:,t) = h; end
                if keep
                    Gs(:,:,t) = G;  Ps(:,:,t) = P;
                    Hs(:,:,t+1) = h; Phs(:,:,t+1) = ph;
                    CRs(:,:,t+1) = cR; CIs(:,:,t+1) = cI;
                end
            end

            hiddenState = dlarray(h);  hiddenPhase = dlarray(ph);
            memoryReal  = dlarray(cR); memoryImaginary = dlarray(cI);
            if isSequence
                Y = dlarray(Yd, 'CBT');
            else
                Y = dlarray(h, 'CB');
            end
            if keep
                memory = struct('G', Gs, 'P', Ps, 'h', Hs, 'ph', Phs, 'cR', CRs, 'cI', CIs);
            else
                memory = [];
            end
        end
    end
end

function [c, s, tt, t2, D, c0, s0, r] = halfAngle(P)
% The original's angle map, epsilons included.
tt = tanh(0.5 * P);
t2 = tt.^2;
D  = 1 + t2 + 1e-9;
c0 = (1 - t2) ./ D;
s0 = (2 .* tt) ./ D;
r  = sqrt(c0.^2 + s0.^2 + 1e-9);
c  = c0 ./ r;
s  = s0 ./ r;
end

function dP = halfAngleBack(dc, ds, tt, t2, D, c0, s0, r)
% Chain rule of halfAngle: (dc, ds) -> dP.
k   = (dc .* c0 + ds .* s0) ./ r.^3;
dc0 = dc ./ r - c0 .* k;
ds0 = ds ./ r - s0 .* k;
D2  = D.^2;
dt  = dc0 .* (-2 .* tt .* (D + 1 - t2) ./ D2) + ds0 .* ((2 .* D - 4 .* t2) ./ D2);
dP  = dt .* 0.5 .* (1 - t2);
end

function v = raw(v)
if isa(v, 'dlarray'), v = extractdata(v); end
end

function out = wrapGrads(out, X)
% trainNetwork's legacy custom-layer path calls extractdata on every output
% of backward(), so return dlarrays; dlnetwork accepts them too.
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
R   = [U, zeros(4*H, H, 'like', U); zeros(3*H, H, 'like', U), Q3];   % [7H x 2H] on [h; phase]
WX  = pagemtimes(Wst, Xd) + bst;                  % [7H x B x T]

hp = zeros(2*H, B, 'like', WX);                   % [h; phase]
cc = zeros(2*H, B, 'like', WX);                   % [Re; Im] memory
HPs = cell(1, T+1); CCs = cell(1, T+1); Ms = cell(1, T);
HPs{1} = hp; CCs{1} = cc;
I2 = reshape(gpuArray(1:2*H*B), 2*H, B);
for t = 1:T
    M = R * hp;
    [hp, cc] = fusedForwardStep(I2, M, WX, cc, t, H, B);
    HPs{t+1} = hp; CCs{t+1} = cc;
    if keep, Ms{t} = M; end
end
HP = cat(3, HPs{:});                              % [2H x B x T+1]
if layer.OutputMode == "sequence"
    Y = dlarray(HP(1:H,:,2:end), 'CBT');
else
    Y = dlarray(hp(1:H,:), 'CB');
end
hS  = dlarray(hp(1:H,:));    phS = dlarray(hp(H+1:end,:));
cRS = dlarray(cc(1:H,:));    cIS = dlarray(cc(H+1:end,:));
if keep
    memory = struct('gpu', true, 'WX', WX, 'M', {Ms}, 'HP', HP, 'CC', cat(3, CCs{:}), 'R', R, 'Wst', Wst);
else
    memory = [];
end
end

function [hp, cc] = fusedForwardStep(I2, M, WX, ccPrev, t, H, B) %#ok<INUSD>
% One time step for every unit and batch element (layout as notrigFastGC).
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
        zf = min(max(WX(wb)       + M(base),       -20), 20);
        zi = min(max(WX(wb + H)   + M(base + H),   -20), 20);
        zg = min(max(WX(wb + 2*H) + M(base + 2*H), -20), 20);
        zo = min(max(WX(wb + 3*H) + M(base + 3*H), -20), 20);
        pf = min(max(WX(wb + 4*H) + M(base + 4*H), -20), 20);
        pn = min(max(WX(wb + 5*H) + M(base + 5*H), -20), 20);
        pg = min(max(WX(wb + 6*H) + M(base + 6*H), -20), 20);
        f  = 1 / (1 + exp(-zf));
        ig = 1 / (1 + exp(-zi));
        o  = 1 / (1 + exp(-zo));
        gR = tanh(zg);
        gI = tanh(pg);
        tf = tanh(0.5 * pf); tf2 = tf * tf; Df = 1 + tf2 + 1e-9;
        c0f = (1 - tf2) / Df; s0f = 2 * tf / Df; rf = sqrt(c0f * c0f + s0f * s0f + 1e-9);
        cf = c0f / rf; sf = s0f / rf;
        tn = tanh(0.5 * pn); tn2 = tn * tn; Dn = 1 + tn2 + 1e-9;
        c0n = (1 - tn2) / Dn; s0n = 2 * tn / Dn; rn = sqrt(c0n * c0n + s0n * s0n + 1e-9);
        cn = c0n / rn; sn = s0n / rn;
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

function out = gpuBackward(layer, X, Xd, W1, W2, U, Q3, dY, dS, memory) %#ok<INUSL>
H = layer.NumHiddenUnits;
[C, B, T] = size(Xd, 1:3);
WX = memory.WX; Ms = memory.M; HP = memory.HP; CC = memory.CC; R = memory.R; Wst = memory.Wst;
isSequence = layer.OutputMode == "sequence";

z = zeros(H, B, 'like', WX);
s = cell(1, 4);
for k = 1:4
    if isempty(dS{k}), s{k} = z; else, s{k} = raw(stripdims(dlarray(dS{k}))); end
end
dhp = [s{1}; s{2}];                               % d[h; phase] flowing into step T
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
    [dSt, dcp] = fusedBackwardStep(I7, Ms{t}, WX, CC, dY, dhp, dcp, t, H, B, yOff, yOn);
    dSs{t} = dSt;
    dhp = Rt * dSt;
end
dSall = cat(3, dSs{:});                           % [7H x B x T]
dS2   = reshape(dSall, 7*H, B*T);
X2    = reshape(Xd, C, B*T);
dWst  = dS2 * X2.';
dbst  = sum(dS2, 2);
hPrev = reshape(HP(1:H,:,1:T),     H, B*T);
pPrev = reshape(HP(H+1:2*H,:,1:T), H, B*T);
dW1 = dWst(1:4*H,:);
dW2 = [dWst(4*H+1:end,:); zeros(H, C, 'like', dWst)];
dU  = dS2(1:4*H,:) * hPrev.';
dQ  = [dS2(4*H+1:end,:) * pPrev.'; zeros(H, H, 'like', dWst)];
db1 = dbst(1:4*H);
db2 = [dbst(4*H+1:end); zeros(H, 1, 'like', dWst)];
dX  = pagemtimes(Wst.', dSall);
if isa(X, 'dlarray') && ~isempty(dims(X))
    dX = dlarray(dX, dims(X));
end
out = {dX, dW1, dW2, dU, dQ, db1, db2};
end

function [dSt, dcpOut] = fusedBackwardStep(I7, M, WX, CC, dY, dhp, dcp, t, H, B, yOff, yOn) %#ok<INUSD>
% Chain rule of one time step (layout as notrigFastGC). Element r of the
% [7H x B] output is the gradient of pre-activation row k (f i g o theta_f
% theta_i g_im) of unit u; the second output carries dRe/dIm of the
% previous memory in rows 1..2H.
epsilon = 1e-12;
H7 = 7*H; H2 = 2*H;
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
        f  = 1 / (1 + exp(-min(max(qf, -20), 20)));
        ig = 1 / (1 + exp(-min(max(qi, -20), 20)));
        o  = 1 / (1 + exp(-min(max(qo, -20), 20)));
        gR = tanh(min(max(qg, -20), 20));
        gI = tanh(min(max(qpg, -20), 20));
        pf = min(max(qpf, -20), 20);
        tf = tanh(0.5 * pf); tf2 = tf * tf; Df = 1 + tf2 + 1e-9;
        c0f = (1 - tf2) / Df; s0f = 2 * tf / Df; rf = sqrt(c0f * c0f + s0f * s0f + 1e-9);
        cf = c0f / rf; sf = s0f / rf;
        pn = min(max(qpn, -20), 20);
        tn = tanh(0.5 * pn); tn2 = tn * tn; Dn = 1 + tn2 + 1e-9;
        c0n = (1 - tn2) / Dn; s0n = 2 * tn / Dn; rn = sqrt(c0n * c0n + s0n * s0n + 1e-9);
        cn = c0n / rn; sn = s0n / rn;
        cRp = CC(cPrev + b*H2 + u);
        cIp = CC(cPrev + b*H2 + H + u);
        cR  = CC(cNow  + b*H2 + u);
        cI  = CC(cNow  + b*H2 + H + u);
        A1 = f * cRp; B1 = f * cIp; A2 = ig * gR; B2 = ig * gI;

        dh  = dhp(b*H2 + u) + yOn * dY(yOff + b*H + u);
        dph = dhp(b*H2 + H + u);
        dcR = dcp(b*H7 + u);
        dcI = dcp(b*H7 + H + u);

        rho  = sqrt(cR * cR + cI * cI);
        tm   = tanh(max(rho, epsilon));
        dout = dh * tm;
        dmag = dh * o * (1 - tm * tm);
        if rho <= epsilon, dmag = 0 * dmag; end
        rinv = 1 / max(rho, 1e-30);
        r2   = rinv * rinv;
        dcR = dcR + dmag * cR * rinv - dph * cI * r2;
        dcI = dcI + dmag * cI * rinv + dph * cR * r2;

        dA1 = dcR * cf + dcI * sf;  dB1 = dcI * cf - dcR * sf;
        dA2 = dcR * cn + dcI * sn;  dB2 = dcI * cn - dcR * sn;

        v2 = 0 * dcR;
        if k == 1
            v  = (dA1 * cRp + dB1 * cIp) * f * (1 - f);  q = qf;
            v2 = dA1 * f;                                 % dRe(c_prev)
        elseif k == 2
            v  = (dA2 * gR + dB2 * gI) * ig * (1 - ig);  q = qi;
            v2 = dB1 * f;                                 % dIm(c_prev)
        elseif k == 3
            v  = dA2 * ig * (1 - gR * gR);  q = qg;
        elseif k == 4
            v  = dout * o * (1 - o);        q = qo;
        elseif k == 5
            dc1 = dcR * A1 + dcI * B1;  ds1 = dcI * A1 - dcR * B1;
            kk  = (dc1 * c0f + ds1 * s0f) / (rf * rf * rf);
            dc0 = dc1 / rf - c0f * kk;  ds0 = ds1 / rf - s0f * kk;
            dt  = dc0 * (-2 * tf * (Df + 1 - tf2) / (Df * Df)) + ds0 * ((2 * Df - 4 * tf2) / (Df * Df));
            v   = dt * 0.5 * (1 - tf2);  q = qpf;
        elseif k == 6
            dc2 = dcR * A2 + dcI * B2;  ds2 = dcI * A2 - dcR * B2;
            kk  = (dc2 * c0n + ds2 * s0n) / (rn * rn * rn);
            dc0 = dc2 / rn - c0n * kk;  ds0 = ds2 / rn - s0n * kk;
            dt  = dc0 * (-2 * tn * (Dn + 1 - tn2) / (Dn * Dn)) + ds0 * ((2 * Dn - 4 * tn2) / (Dn * Dn));
            v   = dt * 0.5 * (1 - tn2);  q = qpn;
        else
            v  = dB2 * ig * (1 - gI * gI);  q = qpg;
        end
        if abs(q) >= 20, v = 0 * v; end                  % clip at +-20
    end
end
