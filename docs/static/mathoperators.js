// MathJax counterpart of the LaTeX package `mathoperators`.
// SEE: https://github.com/randolf-scholz/latex-mathoperators
//
// Load this file as "[mathoperators]/mathoperators.js", with `loader.paths.mathoperators`
// set to its directory, and add "mathoperators" to `tex.packages`.
// Requires the `ams` and `mathtools` packages.
// Entries in `tex.macros` take precedence over the definitions in this file.
(() => {
    const {Configuration} = MathJax._.input.tex.Configuration;
    const {CommandMap, DelimiterMap} = MathJax._.input.tex.TokenMap;
    const {Macro} = MathJax._.input.tex.base.BaseMethods.default;
    const ParseMethods = MathJax._.input.tex.ParseMethods.default;

    /**
     * Parse ``\\dv^n[f]{x}``, ``\\pdv^n[f]{x}``, and ``\\fdv^n[f]{x}``, where ``^n`` and ``[f]`` are optional.
     *
     * MathJax lacks ``\\NewDocumentCommand``, so this ports the ``e{^} o m`` signature by hand.
     *
     * @param {object} parser - MathJax TexParser
     * @param {string} name - Name of the macro being parsed
     * @param {string} op - TeX code of the differential operator
     */
    const parseDerivative = (parser, name, op) => {
        let power = "";
        if (parser.GetNext() === "^") {
            parser.i++;  // skip the ^
            power = `^{${parser.GetArgument(name)}}\\!`;
        }
        const numerator = parser.GetBrackets(name, "");
        const denominator = parser.GetArgument(name);
        const tex = `\\frac{${op}${power} ${numerator}}{${op} ${denominator}${power}}`;
        // Substitute the expansion into the input, like MathJax does for macros.
        parser.string = tex + parser.string.slice(parser.i);
        parser.i = 0;
    };

    /**
     * Parse ``\\atan`` and ``\\atan2``. Ports the ``t2`` signature by hand.
     *
     * @param {object} parser - MathJax TexParser
     * @param {string} name - Name of the macro being parsed
     */
    const parseArctangent = (parser, name) => {
        const suffix = parser.GetNext() === "2" ? "2" : "";
        parser.i += suffix.length;  // skip the 2
        Macro(parser, name, `\\operatorname{atan${suffix}}`);
    };

    new CommandMap("mathoperators", {
        // --- general notation ---
        Im: [Macro, "\\operatorname{Im}"],  // imaginary part
        Re: [Macro, "\\operatorname{Re}"],  // real part
        abs: [Macro, "\\left\\lvert #1\\right\\rvert", 1],  // |x|
        ceil: [Macro, "\\left\\lceil #1 \\right\\rceil", 1],  // ⌈x⌉
        eval: [Macro, "\\left.#1\\right\\rvert", 1],  // evaluate at, e.g. \\eval{f}_{x=0}
        floor: [Macro, "\\left\\lfloor #1 \\right\\rfloor", 1], // ⌊x⌋
        gen: [Macro, "\\left\\langle #1 \\right\\rangle", 1],  // ⟨x⟩ inner product, generated group, …
        iverson: [Macro, "\\left⟦ #1 \\right⟧", 1],  // ⟦x⟧ Iverson bracket
        norm: [Macro, "\\left\\lVert #1\\right\\rVert", 1], // ‖x‖
        op: [Macro, "\\operatorname{#1}", 1],  // ad-hoc operator name
        qq: [Macro, "\\quad\\text{#1}\\quad", 1],  // text with surrounding space
        set: [Macro, "\\left\\{ #1 \\right\\}", 1],  // {x}
        seq: [Macro, "\\left( #1 \\right)", 1],  // (x)
        tuple: [Macro, "\\left( #1 \\right)", 1],  // (x)

        // --- constants ---
        FALSE: [Macro, "\\mathord{\\mathtt{FALSE}}"],
        NA: [Macro, "\\mathord{\\mathtt{NA}}"],  // not available / missing value
        NEGINF: [Macro, "\\mathord{\\mathtt{-INF}}"],  // negative infinity
        NULL: [Macro, "\\mathord{\\mathtt{NULL}}"],  // null pointer
        NaN: [Macro, "\\mathord{\\mathtt{NaN}}"],  // not a number
        POSINF: [Macro, "\\mathord{\\mathtt{INF}}"],  // positive infinity
        TRUE: [Macro, "\\mathord{\\mathtt{TRUE}}"],
        ULP: [Macro, "\\mathord{\\mathtt{ULP}}"],  // unit in the last place
        false: [Macro, "\\mathord{\\mathtt{false}}"],
        nan: [Macro, "\\mathord{\\mathtt{NaN}}"],  // alias of \\NaN
        true: [Macro, "\\mathord{\\mathtt{true}}"],

        // --- linear algebra ---
        Span: [Macro, "\\operatorname{span}"],  // linear span; \\span is a TeX primitive
        adj: [Macro, "\\operatorname{adj}"],  // adjugate matrix
        chol: [Macro, "\\operatorname{chol}"],  // cholesky decomposition
        diag: [Macro, "\\operatorname{diag}"],
        im: [Macro, "\\operatorname{im}"],  // image
        orth: [Macro, "\\operatorname{orth}"],  // orthogonal projection / QR decom
        proj: [Macro, "\\operatorname{proj}"],  // projection operator
        rank: [Macro, "\\operatorname{rank}"],
        spec: [Macro, "\\operatorname{spec}"],  // spectrum
        sym: [Macro, "\\operatorname{sym}"],  // symmetric part
        tr: [Macro, "\\operatorname{tr}"],  // trace
        trace: [Macro, "\\operatorname{trace}"],  // trace (spelled out)
        tril: [Macro, "\\operatorname{tril}"],  // lower triangular
        triu: [Macro, "\\operatorname{triu}"],  // upper triangular

        // --- matrices ---
        // NOTE: The optional argument sets the column alignment, e.g. \\bmat[r]{…}.
        amat: [Macro, "\\left\\langle\\begin{matrix*}[#1] #2 \\end{matrix*}\\right\\rangle", 2, "c"],  // ⟨A⟩ (angle)
        bmat: [Macro, "\\begin{bmatrix*}[#1] #2 \\end{bmatrix*}", 2, "c"],  // [A] (bracket)
        cmat: [Macro, "\\begin{Bmatrix*}[#1] #2 \\end{Bmatrix*}", 2, "c"],  // {A} (curly)
        mat: [Macro, "\\begin{matrix*}[#1] #2 \\end{matrix*}", 2, "c"],  // A (blank)
        nmat: [Macro, "\\begin{Vmatrix*}[#1] #2 \\end{Vmatrix*}", 2, "c"],  // ‖A‖ (norm)
        pmat: [Macro, "\\begin{pmatrix*}[#1] #2 \\end{pmatrix*}", 2, "c"],  // (A) (parentheses)
        vmat: [Macro, "\\begin{vmatrix*}[#1] #2 \\end{vmatrix*}", 2, "c"],  // |A| (vertical)
        // small variants for inline math
        asmat: [Macro, "\\left\\langle\\begin{smallmatrix*}[#1] #2 \\end{smallmatrix*}\\right\\rangle", 2, "c"],  // ⟨A⟩ (angle)
        bsmat: [Macro, "\\begin{bsmallmatrix*}[#1] #2 \\end{bsmallmatrix*}", 2, "c"],  // [A] (bracket)
        csmat: [Macro, "\\begin{Bsmallmatrix*}[#1] #2 \\end{Bsmallmatrix*}", 2, "c"],  // {A} (curly)
        nsmat: [Macro, "\\begin{Vsmallmatrix*}[#1] #2 \\end{Vsmallmatrix*}", 2, "c"],  // ‖A‖ (norm)
        psmat: [Macro, "\\begin{psmallmatrix*}[#1] #2 \\end{psmallmatrix*}", 2, "c"],  // (A) (parentheses)
        smat: [Macro, "\\begin{smallmatrix*}[#1] #2 \\end{smallmatrix*}", 2, "c"],  // A (blank)
        vsmat: [Macro, "\\begin{vsmallmatrix*}[#1] #2 \\end{vsmallmatrix*}", 2, "c"],  // |A| (vertical)

        // --- functions and sets ---
        aff: [Macro, "\\operatorname{aff}"],  // affine hull
        codom: [Macro, "\\operatorname{codom}"],  // codomain
        cone: [Macro, "\\operatorname{cone}"],  // conical hull
        conv: [Macro, "\\operatorname{conv}"],  // convex hull
        dom: [Macro, "\\operatorname{dom}"],  // domain
        supp: [Macro, "\\operatorname{supp}"],  // support
        vol: [Macro, "\\operatorname{vol}"],  // volume

        // --- spaces ---
        Fun: [Macro, "\\operatorname{Fun}"],  // space of functions
        GL: [Macro, "\\operatorname{GL}"],  // general linear group
        Lin: [Macro, "\\operatorname{Lin}"],  // space of linear functions
        Lip: [Macro, "\\operatorname{Lip}"],  // space of Lipschitz functions
        Mat: [Macro, "\\operatorname{Mat}"],  // space of matrices
        Orth: [Macro, "\\operatorname{O}"],  // orthogonal group
        SL: [Macro, "\\operatorname{SL}"],  // special linear group
        SO: [Macro, "\\operatorname{SO}"],  // special orthogonal group
        Seq: [Macro, "\\operatorname{Seq}"],  // sequence space
        Skew: [Macro, "\\operatorname{Skew}"],  // space of skew-symmetric matrices
        Sym: [Macro, "\\operatorname{Sym}"],  // space of symmetric matrices

        // --- calculus ---
        D: [Macro, "\\mathord{\\mathbf{D}}"],  // total derivative
        Hess: [Macro, "\\mathord{\\mathbf{H}}"],  // Hessian
        Jac: [Macro, "\\mathord{\\mathbf{J}}"],  // Jacobian
        curl: [Macro, "\\operatorname{curl}"],
        dd: [Macro, "\\mathop{}\\!\\mathrm{d}"],  // differential
        divg: [Macro, "\\operatorname{div}"],  // divergence
        dv: [parseDerivative, "\\dd"],  // derivative
        fdv: [parseDerivative, "\\delta"],  // functional derivative
        grad: [Macro, "\\operatorname{grad}"],  // gradient
        hvp: [Macro, "\\operatorname{hvp}"],  // Hessian-vector product
        jvp: [Macro, "\\operatorname{jvp}"],  // Jacobian-vector product
        pdv: [parseDerivative, "\\partial"],  // partial derivative
        vjp: [Macro, "\\operatorname{vjp}"],  // vector-Jacobian product

        // --- optimization ---
        argmax: [Macro, "\\operatorname*{arg\\,max}"],
        argmin: [Macro, "\\operatorname*{arg\\,min}"],
        essinf: [Macro, "\\operatorname*{ess\\,inf}"],  // essential infimum
        esssup: [Macro, "\\operatorname*{ess\\,sup}"],  // essential supremum
        maximize: [Macro, "\\operatorname*{maximize}"],
        minimize: [Macro, "\\operatorname*{minimize}"],

        // --- trigonometry ---
        // NOTE: MathJax already defines \\sin, \\cos, \\tan, \\csc, \\sec, \\cot,
        //  \\sinh, \\cosh, \\tanh, \\coth, \\arcsin, \\arccos, and \\arctan.
        acos: [Macro, "\\operatorname{acos}"],
        acosh: [Macro, "\\operatorname{acosh}"],
        acot: [Macro, "\\operatorname{acot}"],
        acsc: [Macro, "\\operatorname{acsc}"],
        arccot: [Macro, "\\operatorname{arccot}"],
        arccsc: [Macro, "\\operatorname{arccsc}"],
        arcosh: [Macro, "\\operatorname{arcosh}"],
        arcsec: [Macro, "\\operatorname{arcsec}"],
        arsinh: [Macro, "\\operatorname{arsinh}"],
        artanh: [Macro, "\\operatorname{artanh}"],
        asec: [Macro, "\\operatorname{asec}"],
        asin: [Macro, "\\operatorname{asin}"],
        asinh: [Macro, "\\operatorname{asinh}"],
        atan: [parseArctangent],  // \\atan or \\atan2
        atanh: [Macro, "\\operatorname{atanh}"],
        csch: [Macro, "\\operatorname{csch}"],
        sech: [Macro, "\\operatorname{sech}"],

        // --- special functions ---
        erf: [Macro, "\\operatorname{erf}"],  // error function
        erfc: [Macro, "\\operatorname{erfc}"],  // complementary error function
        id: [Macro, "\\operatorname{id}"],  // identity function
        rect: [Macro, "\\operatorname{rect}"],  // rect function (also known as boxcar)
        sign: [Macro, "\\operatorname{sign}"],  // signum
        sinc: [Macro, "\\operatorname{sinc}"],  // sinus cardinalis function

        // --- probability theory ---
        Cov: [Macro, "\\operatorname{Cov}"],  // covariance
        E: [Macro, "\\operatorname{\\mathbf{E}}"],  // expected value
        KL: [Macro, "\\operatorname{KL}"],  // kullback-leibler divergence
        Law: [Macro, "\\operatorname{Law}"],  // distribution of a random variable
        Median: [Macro, "\\operatorname{Median}"],
        Var: [Macro, "\\operatorname{\\mathbf{Var}}"],  // variance
        corr: [Macro, "\\operatorname{corr}"],  // correlation
        given: [Macro, "\\mid"],  // conditional probability
        iidsim: [Macro, "\\mathrel{\\overset{\\mathclap{\\scriptscriptstyle\\mathsf{iid}}}{\\sim}}"],  // independent and identically distributed
        indep: [Macro, "\\mathrel{\\perp\\!\\!\\!\\perp}"],  // independence
        std: [Macro, "\\operatorname{std}"],  // standard deviation

        // --- machine learning ---
        CRPS: [Macro, "\\operatorname*{CRPS}"],  // continuous ranked probability score
        NLL: [Macro, "\\operatorname*{NLL}"],  // negative log-likelihood
        clip: [Macro, "\\operatorname{clip}"],  // clipping operator
        logit: [Macro, "\\operatorname{logit}"],  // log-odds
        logsumexp: [Macro, "\\operatorname{logsumexp}"],  // logarithm of the sum of exponentials
        mae: [Macro, "\\operatorname{\\mathbf{MAE}}"],  // mean absolute error
        mse: [Macro, "\\operatorname{\\mathbf{MSE}}"],  // mean squared error
        nd: [Macro, "\\operatorname{\\mathbf{ND}}"],  // normalized deviation
        nrmse: [Macro, "\\operatorname{\\mathbf{NRMSE}}"],  // normalized root mean squared error
        prox: [Macro, "\\operatorname{prox}"],  // proximal operator
        relu: [Macro, "\\operatorname{ReLU}"],  // rectified linear unit
        rmse: [Macro, "\\operatorname{\\mathbf{RMSE}}"],  // root mean squared error
        sigmoid: [Macro, "\\operatorname{sigmoid}"],  // logistic function
        softmax: [Macro, "\\operatorname{softmax}"],  // normalized exponential
        softplus: [Macro, "\\operatorname{softplus}"],  // smooth approximation of ReLU

        // --- other operators ---
        dist: [Macro, "\\operatorname{dist}"],
        where: [Macro, "\\operatorname{where}"],
    });

    // Let \\left and \\right accept these characters, which MathJax does not support by default.
    new DelimiterMap("mathoperators-delimiters", ParseMethods.delimiter, {"⟦": "⟦", "⟧": "⟧"});

    // Mark the extension as compatible; otherwise the loader warns about a missing version.
    MathJax.loader.checkVersion("[mathoperators]/mathoperators.js", MathJax.version, "tex-extension");
    Configuration.create("mathoperators", {
        handler: {macro: ["mathoperators"], delimiter: ["mathoperators-delimiters"]},
    });
})();
