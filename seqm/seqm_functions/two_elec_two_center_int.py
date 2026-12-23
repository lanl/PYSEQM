import math

import torch

from seqm.utils.torch_compile import optional_compile_function

from .RotationMatrixD import GenerateRotationMatrix, Rotate2Center2Electron
from .cal_par import AIJL, POIJ, clamped_hpp, sp_additive_terms
from .two_elec_two_center_int_local_frame import two_elec_two_center_int_local_frame as TETCILF
from .two_elec_two_center_int_local_frame_d_orbitals import two_elec_two_center_int_local_frame_d_orbitals as TETCILFDO
from .constants import ev, has_d_shell


_PM6_D_PARAM_CACHE = {}
_rotate_sp_integrals_dispatch = None

_SP_PAIR_FIRST = torch.tensor([0, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=torch.long)
_SP_PAIR_SECOND = torch.tensor([0, 0, 1, 0, 1, 2, 0, 1, 2, 3], dtype=torch.long)
_SP_LOCAL_OUT = torch.tensor(
    [0,1,2,5,9,10,11,12,15,19,20,21,22,25,29,33,34,43,44,50,51,52,55,59,66,67,76,77,88,90,91,92,95,99], dtype=torch.long
)
_SP_LOCAL_RI = torch.tensor(
    [0,4,10,11,11,1,5,12,13,13,2,7,15,17,17,6,14,9,19,3,8,16,18,20,6,14,9,19,21,3,8,16,20,18], dtype=torch.long
)
_SP_XH_LOCAL_OUT = torch.tensor([0, 1, 2, 5, 9], dtype=torch.long)
_SP_XH_LOCAL_RI = torch.tensor([0, 1, 2, 3, 3], dtype=torch.long)


def enable_two_center_compile(mode=None, **options):
    global _rotate_sp_integrals_dispatch
    compile_options = dict(options)
    if mode is not None:
        compile_options["mode"] = mode
    _rotate_sp_integrals_dispatch = optional_compile_function(
        _rotate_sp_integrals_kernel, compile_options=compile_options, label="two_center.rotate_sp_integrals"
    )


def _pm6_d_param_key(method, category, z, qn0, zetas, zetap, zetad, zs, zp, zd, g2sd):
    return (
        method,
        category,
        int(z),
        int(qn0),
        float(zetas),
        float(zetap),
        float(zetad),
        float(zs),
        float(zp),
        float(zd),
        float(g2sd),
    )

def _pm6_d_param_from_key(key):
    cached = _PM6_D_PARAM_CACHE.get(key)
    if cached is not None:
        return cached
    method, category, z, qn0, zetas, zetap, zetad, zs, zp, zd, g2sd = key
    ds_add = 0.0
    dp_add = 0.0
    dd_add = 0.0
    dd0_add = 0.0
    dd4 = 0.0
    dp3 = 0.0
    aij52 = 0.0
    aij43 = 0.0
    aij63 = 0.0

    if category == "A":
        dp_add = (4.0 / 15.0) * GetSlaterCondonParameter(
            1, qn0, zp, qn0 - 1, zd, qn0, zp, qn0 - 1, zd
        )
        if g2sd > 1.0e-9:
            ds_add = 0.2 * g2sd
        else:
            ds_add = 0.2 * GetSlaterCondonParameter(
                2, qn0, zs, qn0 - 1, zd, qn0, zs, qn0 - 1, zd
            )
        dd_add = (4.0 / 49.0) * GetSlaterCondonParameter(
            2, qn0 - 1, zd, qn0 - 1, zd, qn0 - 1, zd, qn0 - 1, zd
        )
        dd0_add = GetSlaterCondonParameter(
            0, qn0 - 1, zd, qn0 - 1, zd, qn0 - 1, zd, qn0 - 1, zd
        )
        dd4 = GetSlaterCondonParameter(
            4, qn0 - 1, zd, qn0 - 1, zd, qn0 - 1, zd, qn0 - 1, zd
        )
        dp3 = (27.0 / 245.0) * GetSlaterCondonParameter(
            3, qn0, zp, qn0 - 1, zd, qn0, zp, qn0 - 1, zd
        )
        aij52 = AIJL(zetap, zetad, qn0, qn0 - 1, 1)
        aij43 = AIJL(zetas, zetad, qn0, qn0 - 1, 2)
        aij63 = AIJL(zetad, zetad, qn0 - 1, qn0 - 1, 2)
    elif category == "B":
        ds_add = 0.2 * GetSlaterCondonParameter(
            2, qn0, zs, qn0, zd, qn0, zs, qn0, zd
        )
        dp_add = (4.0 / 15.0) * GetSlaterCondonParameter(
            1, qn0, zp, qn0, zd, qn0, zp, qn0, zd
        )
        dd_add = (4.0 / 49.0) * GetSlaterCondonParameter(
            2, qn0, zd, qn0, zd, qn0, zd, qn0, zd
        )
        dd0_add = GetSlaterCondonParameter(
            0, qn0, zd, qn0, zd, qn0, zd, qn0, zd
        )
        dd4 = GetSlaterCondonParameter(
            4, qn0, zd, qn0, zd, qn0, zd, qn0, zd
        )
        dp3 = (27.0 / 245.0) * GetSlaterCondonParameter(
            3, qn0, zp, qn0, zd, qn0, zp, qn0, zd
        )
        aij52 = AIJL(zetap, zetad, qn0, qn0, 1)
        aij43 = AIJL(zetas, zetad, qn0, qn0, 2)
        aij63 = AIJL(zetad, zetad, qn0, qn0, 2)

    cached = (ds_add, dp_add, dd_add, dd0_add, dd4, dp3, aij52, aij43, aij63)
    _PM6_D_PARAM_CACHE[key] = cached
    return cached
#two electron two center integrals
def two_elec_two_center_int(const,idxi, idxj, ni, nj, xij, rij, Z, 
                            zetas, zetap, zetad, zs, zp, zd,  gss, gpp, gp2, hsp, F0SD, G2SD, rho_core, alpha, chi, themethod, has_d):
    """
    two electron two center integrals in molecule frame
    """

    #two electron two center integrals
    # ni, nj, xij, rij for each pair
    # Z, zetas, zetap, gss, gpp, gp2, hsp for each atom

    #rotate(ni,nj,xij,rij,tore,da,db, qa,qb, rho0a,rho0b, rho1a,rho1b, rho2a,rho2b, cutoff=1.0e10):
    # ni, nj, xij, rij, da, db, qa, qb, rho0a, rho0b ... rho2b, shape (napirs,)
    # tore: dictionary type tensor tore[1]=1,
    #       valence shell charge for H, tore[6]=4, valence shell charge for C
    tore = const.tore
    qn = const.qn
    qnd = const.qnD_int
    hppd = clamped_hpp(gpp, gp2)
    qn0=qn[Z]
    #Z==0 is for padding zero
    isX = Z>2   # Heavy atom
    #### populations elements with d-oribitals
    ###Need extra rho to hold additive terms
    rho_0=torch.zeros_like(qn0)
    rho_1=torch.zeros_like(qn0)
    rho_2=torch.zeros_like(qn0)
    rho_2d=torch.zeros_like(qn0)



    dd=torch.zeros_like(qn0)
    qq=torch.zeros_like(qn0)
    ###Aditional charge seperations we can have with d-oribitals
    dp=torch.zeros_like(qn0)
    ds=torch.zeros_like(qn0)
    dorbdorb=torch.zeros_like(qn0)
    ###

    # dd, qq and the rho_0..2 additive terms come from one shared definition (also used by the derivatives)
    dd, qq, rho_0, rho_1, rho_2 = sp_additive_terms(const, Z, zetas, zetap, gss, gpp, gp2, hsp)

###Correct coefficients?
### 1/5, 4/15, 3/49, 1 or values from paper?

    dsAdditiveTerm=torch.zeros_like(qn0)
    dpAdditiveTerm=torch.zeros_like(qn0)
    ddAdditiveTerm=torch.zeros_like(qn0)
    dd0AdditiveTerm=torch.zeros_like(qn0)
    AIJ52    = torch.zeros_like(qn0)
    AIJ43    = torch.zeros_like(qn0)
    AIJ63    = torch.zeros_like(qn0)
##    AIJ22 = torch.zeros_like(qn0)

    dd4 = torch.zeros_like(qn0)
    dp3 = torch.zeros_like(qn0)
    mask_a = ((Z > 20) & (Z < 30)) | ((Z > 38) & (Z < 48)) | ((Z > 70) & (Z < 80)) | (Z == 57)
    if has_d:
        mask_b = has_d_shell(Z) & ~mask_a  # main-group elements with d orbitals
    else:
        mask_b = torch.zeros_like(mask_a)
    active = mask_a | mask_b
    if active.any():
        active_idx = active.nonzero(as_tuple=False).squeeze(1).tolist()
        key_map = {}
        for idx in active_idx:
            zi = int(Z[idx].item())
            if mask_a[idx]:
                category = "A"
            elif mask_b[idx]:
                category = "B"
            else:
                continue
            key = _pm6_d_param_key(
                themethod,
                category,
                zi,
                qn0[idx].item(),
                zetas[idx].item(),
                zetap[idx].item(),
                zetad[idx].item(),
                zs[idx].item(),
                zp[idx].item(),
                zd[idx].item(),
                G2SD[idx].item(),
            )
            key_map.setdefault(key, []).append(idx)
        for key, idxs in key_map.items():
            ds_add, dp_add, dd_add, dd0_add, dd4_val, dp3_val, aij52, aij43, aij63 = _pm6_d_param_from_key(key)
            idxs_t = torch.as_tensor(idxs, device=Z.device)
            dsAdditiveTerm[idxs_t] = ds_add
            dpAdditiveTerm[idxs_t] = dp_add
            ddAdditiveTerm[idxs_t] = dd_add
            dd0AdditiveTerm[idxs_t] = dd0_add
            dd4[idxs_t] = dd4_val
            dp3[idxs_t] = dp3_val
            AIJ52[idxs_t] = aij52
            AIJ43[idxs_t] = aij43
            AIJ63[idxs_t] = aij63
            

    dp= AIJ52/math.sqrt(5)
    isY = qnd[Z] > 0
    D = torch.sqrt(AIJ43*math.sqrt(1.0000/15.0000))*math.sqrt(2.0000)
    ds = D
    DS = torch.zeros_like(qn0)
    DS[isY] = POIJ(2,D[isY],dsAdditiveTerm[isY])

    DD0 = torch.zeros_like(qn0)
    FG = dd0AdditiveTerm + ddAdditiveTerm + 4/49*dd4
    FG1 = dd0AdditiveTerm + 0.5*ddAdditiveTerm - 24/441*dd4
    FG2 = dd0AdditiveTerm - ddAdditiveTerm + 6/441*dd4
    DD0[isY] = POIJ(0,1.00000,0.20000*(FG[isY]+2.00000*FG1[isY]+2.00000*FG2[isY]))

    D = AIJ52/math.sqrt(5.0000)
    FG=dpAdditiveTerm+dp3
    FG1=3/49*245/27*dp3
    DP = torch.zeros_like(qn0)
    DP[isY] = POIJ(1,D[isY],FG[isY]-1.8000*FG1[isY])
    D        = AIJ63/7.0000
    D        = torch.sqrt(2.0000*D)
    dorbdorb = D
    FG= 3/4*ddAdditiveTerm+20/441*dd4
    FG1=35/441*dd4
    DD = torch.zeros_like(qn0)
    DD[isY] = POIJ(2,D[isY],FG[isY]-(20.0000/35.0000)*FG1[isY])
#    y = torch.sqrt((2*qn0+1)*(2*qn0+2)/20.00000) / zetap
#    x = POIJ(2,y*math.sqrt(2),hpp[isY])

    if has_d:
        rho_2d[isX] = POIJ(2,qq[isX]*math.sqrt(2),hppd[isX])
    ##rho_2[isX] = POIJ(2,qq[isX]*math.sqrt(2),hpp[isX])

    w, e1b, e2a, riXH, ri = \
        rotate(ni, nj, xij, rij, \
               tore, dd[idxi],dd[idxj], \
               qq[idxi],qq[idxj], \
               dp[idxi],dp[idxj], \
               ds[idxi],ds[idxj], \
               dorbdorb[idxi],dorbdorb[idxj], \
               rho_0[idxi],rho_0[idxj], \
               rho_1[idxi],rho_1[idxj], \
               rho_2[idxi],rho_2[idxj], \
               DD0[idxi]*isY[idxi],DD0[idxj]*isY[idxj], \
               DP[idxi]*isY[idxi],DP[idxj]*isY[idxj], \
               ##rho_3[idxi],rho_3[idxj], \
               ##rho_4[idxi],rho_4[idxj], \
               DS[idxi]*isY[idxi],DS[idxj]*isY[idxj], \
               ##rho_6[idxi],rho_6[idxj], \
               DD[idxi]*isY[idxi],DD[idxj]*isY[idxj], \
               alpha, themethod, has_d, rho_2d[idxi],rho_2d[idxj],rho_core[idxi],rho_core[idxj])

    rho0aTMP = rho_0[idxi].clone()
    rho0bTMP = rho_0[idxj].clone()
    A = (rho_core[idxi] != 0.000)
    B = (rho_core[idxj] != 0.000)

    rho0aTMP[A] =rho_core[idxi][A]
    rho0bTMP[B] =rho_core[idxj][B]
    
    return w, e1b, e2a,rho0aTMP,rho0bTMP, riXH, ri

def two_elec_two_center_local_sp(const, idxi, idxj, ni, nj, rij, Z, zetas, zetap, gss, gpp, gp2, hsp, themethod):
    """
    Local-frame s/p two-center integrals of every pair, which depend on the pair distance only:
    ``wHH`` (H-H), ``riXH`` (heavy-H) and ``ri`` (heavy-heavy) as returned by the local-frame routine. This is
    the s/p part of ``two_elec_two_center_int``; ``rotate_sp_local`` turns them into molecular-frame integrals.
    """
    dd, qq, rho_0, rho_1, rho_2 = sp_additive_terms(const, Z, zetas, zetap, gss, gpp, gp2, hsp)

    wHH, riXH, ri, _, _, _ = TETCILF(
        ni, nj, rij, const.tore,
        dd[idxi], dd[idxj], qq[idxi], qq[idxj], rho_0[idxi], rho_0[idxj],
        rho_1[idxi], rho_1[idxj], rho_2[idxi], rho_2[idxj], themethod,
    )
    return {"wHH": wHH, "riXH": riXH, "ri": ri}


def rotate_sp_local(local, tore, ni, nj, xij):
    """Rotate ``two_elec_two_center_local_sp`` integrals to the molecular frame: ``w`` (10x10), ``e1b``, ``e2a``."""
    e1b, e2a, wXH, w = w_in_bond_frame(None, tore, ni, nj, xij, local["riXH"], local["ri"], local["wHH"])
    HH = (ni == 1) & (nj == 1)
    XH = (ni > 1) & (nj == 1)
    XX = (ni > 1) & (nj > 1)
    wc = torch.zeros(ni.shape[0], 10, 10, dtype=w.dtype, device=w.device)
    wc[HH, 0, 0] = local["wHH"]
    wc[XH, :, 0] = wXH
    wc[XX] = w.reshape((-1, 10, 10))
    return {"w": wc, "e1b": e1b, "e2a": e2a}


#rotate: rotate the two electron two center integrals from local frame to molecule frame
def rotate(ni,nj,xij,rij,tore,da,db, qa,qb, dpa, dpb, dsa, dsb, dda, ddb, rho0a,rho0b, rho1a,rho1b, rho2a,rho2b, rho3a,rho3b, rho4a,rho4b, rho5a,rho5b, rho6a,rho6b, diadia, themethod, has_d, rho2ad,rho2bd, rho_corea, rho_coreb, cutoff=1.0e10):
    """
    rotate the two elecron two center integrals from local frame to molecule frame
    """
    
    dtype =  xij.dtype
    device = xij.device
#    t0 =    time.time() 
    # in mopac, xij = xi - xj for rotate, rather than the general one, xj-xi
    # thus put minus sign on xij
    # ni, nj, xij, rij, da, db, qa, qb, rho0a, rho0b ... rho2b, shape (napirs,)
    # tore: dictionary type tensor tore[1]=1,
    #       valence shell charge for H, tore[6]=4, valence shell charge for C

    #   ROTATE CALCULATES THE TWO-PARTICLE INTERACTIONS.
    #
    #   ON INPUT  NI     = ATOMIC NUMBER OF FIRST ATOM.
    #             NJ     = ATOMIC NUMBER OF SECOND ATOM.
    #
    # ON OUTPUT W      = ARRAY OF TWO-ELECTRON REPULSION INTEGRALS.
    #           E1B,E2A= ARRAY OF ELECTRON-NUCLEAR ATTRACTION INTEGRALS,
    #                    E1B = ELECTRON ON ATOM NI ATTRACTING NUCLEUS OF NJ.
    # for the local frame, refer to TwoElectronTwoCenterIntegralsLocalFrame.py
    # repp.f
    # xij, unit vector from atom i to atom j, shape (npairs, 3)
    # ni>=nj, shape (npairs, )
    # rij, distance between atom i and atom j in atomic unit, shape (npairs,)
    # tore, da, db, qa, qb, rho0, rho1, rho2 ==> refer to TwoElectronTwoCenterIntegralsLocalFrame.py
    # cutoff, not used
    #***************************************************************************
    #the inner cutoff in rotate.f is sqrt(2e-5) Angstrom = 0.00447 Angstrom
    #default inner cutoff in data_loader is 0.001 Angstrom
    # +++++
    # in this module, xij is the unit vector for the direction of atom i -> j
    # update data_loader soon
    # +++++
    #***************************************************************************
    #xij = xij0/torch.norm(xij,dim=1,keepdim=True)
    YH = has_d_shell(ni)  & (nj==1)
    YX = has_d_shell(ni) & ~has_d_shell(nj) & (nj != 1)
    YY = has_d_shell(ni) & has_d_shell(nj)

    #enuc is not computed at this moment
#    if(themethod == "PM6"):
#        HH = (ni==1) & (nj==1)
#        XH =((ni <= 12) | ((ni >= 18) & (ni <=20)) | ((ni >= 30) & (ni <= 32)) | ((ni >= 36) & (ni <= 38)) | ((ni >= 48) & (ni <= 50)) | ((ni >= 54) & (ni <= 56)) | ((ni >= 80) & (ni <= 83))) & (ni !=1) & (nj==1)
#        XX =((ni <= 12) | ((ni >= 18) & (ni <=20)) | ((ni >= 30) & (ni <= 32)) | ((ni >= 36) & (ni <= 38)) | ((ni >= 48) & (ni <= 50)) | ((ni >= 54) & (ni <= 56)) | ((ni >= 80) & (ni <= 83))) & (ni !=1) & \
#            ((nj <= 12) | ((nj >= 18) & (nj <=20)) | ((nj >= 30) & (nj <= 32)) | ((nj >= 36) & (nj <= 38)) | ((nj >= 48) & (nj <= 50)) | ((nj >= 54) & (nj <= 56)) | ((nj >= 80) & (nj <= 83))) & (nj !=1)

 #   else:
    HH = (ni==1) & (nj==1)
    XH = (ni>1) & (nj==1) 
    XX = (ni>1) & (nj>1) 
    #rij = torch.where(rij>cutoff, torch.tensor(cutoff,dtype=dtype),rij)
    #ni>=nj
    #
    #w[1] (s s/s s)
    #wHH = ri[1]

    wHH, riXH, ri, coreHH, coreXH, core = \
           TETCILF(ni,nj,rij, tore, \
                da, db, qa,qb, rho0a,rho0b, rho1a,rho1b, rho2a,rho2b,themethod)
    riXHPM6 = riXH.clone()
    riPM6a = ri.clone()
    riPM6b = ri.clone()
    if(rho_corea.sum() > 0 or rho_coreb.sum() > 0 ):
       rho0aTMP = rho0a.clone()
       rho0bTMP = rho0b.clone()
       A = (rho_corea != 0.000)
       B = (rho_coreb != 0.000)

       rho0aTMP[A] =rho_corea[A]
       rho0bTMP[B] =rho_coreb[B]
       _, riXHPM6, riPM6b, _, _, _ = \
           TETCILF(ni,nj,rij, tore, \
                da, db, qa,qb, rho0a,rho0bTMP, rho1a,rho1b, rho2a,rho2b,themethod)


       _, riXHPM6, riPM6a, _, _, _ = \
           TETCILF(ni,nj,rij, tore, \
                da, db, qa,qb, rho0aTMP,rho0b, rho1a,rho1b, rho2a,rho2b,themethod)

    e1b, e2a, wXH, w = w_in_bond_frame(None,tore,ni, nj, xij, riXH, ri, wHH)

    if has_d:
        # only pairs with a d atom are rotated, so build the (15, 45) rotation matrices for those alone
        KK = YH | YX | YY
        dRotationMatrix = torch.zeros(xij.shape[0], 15, 45, dtype=dtype, device=device)
        if KK.any():
            dRotationMatrix[KK] = GenerateRotationMatrix(rotate_to_bond_frame(-xij[KK]))

        riYH, riYX, riYY, coreYH, coreYX, coreYY = \
                TETCILFDO(ni,nj,rij, tore, \
                da, db, qa,qb, dpa, dpb, dsa, dsb, dda, ddb, \
                rho0a,rho0b, rho1a,rho1b, rho2ad,rho2bd, rho3a,rho3b, rho4a,rho4b, rho5a,rho5b, rho6a,rho6b, diadia, themethod, \
                  dRotationMatrix,ri,riXH,rho_corea,rho_coreb, riXHPM6,riPM6a, riPM6b)




        e1bD = torch.zeros((rij.shape[0],9,9),dtype=dtype, device=device)
        e2aD = torch.zeros_like(e1bD)
        ########## HH ##########

 
        ########## XH ##########
        e1bD[ HH | XH | XX, :4, :4] = e2a
        e2aD[ HH | XH | XX, :4, :4] = e1b

        ########## YH, YX, YY: packed upper triangles (column order) of the d-containing blocks ##########
        def fill(target, mask, packed, n):
            c, r = torch.tril_indices(n, n)
            target[mask.nonzero()[:, 0, None], r, c] = -packed

        fill(e1bD, YH, coreYH[..., 0:1], 1)
        fill(e2aD, YH, coreYH[..., 1:46], 9)
        fill(e1bD, YX, coreYX[..., 0:10], 4)
        fill(e2aD, YX, coreYX[..., 10:55], 9)
        fill(e2aD, YY, coreYY[..., 0:45], 9)
        fill(e1bD, YY, coreYY[..., 45:90], 9)


        # w is returned flat: the 10x10 blocks of the pairs without a d atom, then the 45x45 blocks of the d pairs
        # (both transposed, as prepare_two_center expects them)
        wsp = torch.zeros(rij.shape[0], 10, 10, dtype=dtype, device=device)
        wsp[HH, 0, 0] = wHH
        wsp[XH, :, 0] = wXH
        wsp[XX] = w.reshape((-1, 10, 10))

        wc = torch.zeros(int(KK.sum()), 45, 45, dtype=dtype, device=device)
        wc[YH[KK], 0, :45] = riYH
        wc[YX[KK], :10, :45] = riYX.reshape((-1, 10, 45))
        wc[YY[KK]] = riYY.reshape((-1, 45, 45))
        wc[(XH & KK)[KK], :10, 0] = wXH[KK[XH]]  # XH and XX also contain the pairs with a d atom
        wc[(XX & KK)[KK], :10, :10] = w.reshape((-1, 10, 10))[KK[XX]]
        wd = Rotate2Center2Electron(wc, dRotationMatrix[KK]).transpose(1, 2)
        wcRotated = torch.cat((wsp[~KK].reshape(-1), wd.reshape(-1)))

        return wcRotated, e1bD, e2aD, None, None
    wc  = torch.zeros(rij.shape[0],10,10,dtype=dtype, device=device)
    wc[HH,0,0] = wHH
    wc[XH,:,0] = wXH
    wc[XX] = w.reshape((-1,10,10))
    
    return wc, e1b, e2a, riXH, ri


def GetSlaterCondonParameter(K,NA,EA,NB,EB,NC,EC,ND,ED):


#     CALCULATE THE RADIAL PART OF ONE-CENTER TWO-ELECTRON INTEGRALS
#     (SLATER-CONDON PARAMETER).
#     K     - TYPE OF INTEGRAL, CAN BE EQUAL TO 0,1,2,3,4 IN SPD-BASIS
#     NA,NB - PRINCIPLE QUANTUM NUMBER OF AO, ELECTRON 1
#     EA,EB - EXPONENTS OF AO, ELECTRON 1
#     NC,ND - PRINCIPLE QUANTUM NUMBER OF AO, ELECTRON 2
#     EC,ED - EXPONENTS OF AO, ELECTRON 2
      NA = int(NA)
      NB = int(NB)
      NC = int(NC)
      ND = int(ND)




      AEA    = math.log(EA)
      AEB    = math.log(EB)
      AEC    = math.log(EC)
      AED    = math.log(ED)
      NAB    = NA+NB
      NCD    = NC+ND
      ECD    = EC+ED
      EAB    = EA+EB
      E      = ECD+EAB
      N      = NAB+NCD
      AE     = math.log(E)
      A2     = math.log(2)
      ACD    = math.log(ECD)
      AAB    = math.log(EAB)
      C      = math.exp(math.log(math.factorial(N-1))+NA*AEA+NB*AEB+NC*AEC+ND*AED 
                   +0.5*(AEA+AEB+AEC+AED)+A2*(N+2) 
                   -0.5*(math.log(math.factorial(2*NA))+math.log(math.factorial(2*NB))   
                   +math.log(math.factorial(2*NC))+math.log(math.factorial(2*ND)))-AE*N)
      C      = C*ev
      S0     = 1/E
      S1     = 0
      S2     = 0
      M      = NCD-K
      I      = 1
      while(I <= M):
          S0     = S0*E/ECD
          S1     = S1+S0*(binom(NCD-K-1,I-1)-binom(NCD+K+1-1,I-1))/binom(N-1,I-1)
          I = I + 1
      M1     = M+1
      M2     = NCD+K+1
      I      = M1
      while(I <= M2):
          S0     = S0*E/ECD
          S2     = S2+S0*binom(M2-1,I-1)/binom(N-1,I-1)
          I = I + 1
      S3     = math.exp(AE*N-ACD*M2-AAB*(NAB-K))/binom(N-1,M2-1)
      slaterCondon = C*(S1-S2+S3)
      return slaterCondon

def binom(a, b):
#      j = 0
#      try:
#          k = torch.zeros_like(a)
#          while( j < a.shape[0]):
#              n = math.factorial(a[j])
#              m = math.factorial(b[j])
#              o = math.factorial(a[j]-b[j])
#              k[j] = n/(m*(o))
#              j = j + 1
#      except:
      n = math.factorial(a)
      m = math.factorial(b)
      o = math.factorial(a-b)
      k = n/(m*(o))

      return k 

def w_in_bond_frame(mol, tore, ni, nj, xij, riXH, ri, wHH):
    HH = (ni == 1) & (nj == 1)
    XH = (ni > 1) & (nj == 1)
    XX = (ni > 1) & (nj > 1)

    kernel = _rotate_sp_integrals_dispatch or _rotate_sp_integrals_kernel
    wXH, w = kernel(xij[XH], xij[XX], riXH, ri)

    e1b = torch.zeros((xij.shape[0], 4, 4), dtype=w.dtype, device=w.device)
    e2a = torch.zeros((xij.shape[0], 4, 4), dtype=w.dtype, device=w.device)
    w_ = w.view(-1, 10, 10)
    p = _SP_PAIR_FIRST.to(xij.device)
    q = _SP_PAIR_SECOND.to(xij.device)
    for target, mask, values, atoms in (
        (e1b, XH, wXH, nj),
        (e1b, XX, w_[:, :, 0], nj),
        (e2a, XX, w_[:, 0, :], ni),
    ):
        idx = torch.where(mask)[0]
        target[idx[:, None], q, p] = -tore[atoms[idx], None] * values
    e1b[HH, 0, 0] = e2a[HH, 0, 0] = -tore[1] * wHH
    e2a[XH, 0, 0] = -tore[ni[XH]] * wXH[:, 0]

    # MOPAC (spcore in mndod.F90) only evaluates the p-type core attraction for atoms with Z >= 3: the p orbitals of
    # He are not attracted by the other nucleus, only its s orbital is.
    for e, he in ((e1b, ni == 2), (e2a, nj == 2)):
        e[he, 1:, :] = 0.0
        e[he, :, 1:] = 0.0

    return e1b, e2a, wXH, w


def _pair_rotation_matrix(rot):
    device = rot.device
    first = _SP_PAIR_FIRST.to(device=device)
    second = _SP_PAIR_SECOND.to(device=device)

    U = torch.zeros((rot.shape[0], 4, 4), dtype=rot.dtype, device=device)
    U[:, 0, 0] = 1.0
    U[:, 1:, 1:] = rot

    transform = U[:, first[:, None], first[None, :]] * U[:, second[:, None], second[None, :]]
    swapped = U[:, second[:, None], first[None, :]] * U[:, first[:, None], second[None, :]]
    transform = transform + swapped * (first != second).reshape(1, -1, 1)
    return transform.transpose(1, 2)


def pair_rotation_matrix_derivative(rot, rot_der):
    device = rot.device
    first = _SP_PAIR_FIRST.to(device=device)
    second = _SP_PAIR_SECOND.to(device=device)

    U = torch.zeros((rot.shape[0], 4, 4), dtype=rot.dtype, device=device)
    U[:, 0, 0] = 1.0
    U[:, 1:, 1:] = rot
    dU = torch.zeros((rot.shape[0], 3, 4, 4), dtype=rot.dtype, device=device)
    dU[:, :, 1:, 1:] = rot_der

    a_k = U[:, first[:, None], first[None, :]].unsqueeze(1)
    b_l = U[:, second[:, None], second[None, :]].unsqueeze(1)
    b_k = U[:, second[:, None], first[None, :]].unsqueeze(1)
    a_l = U[:, first[:, None], second[None, :]].unsqueeze(1)
    da_k = dU[:, :, first[:, None], first[None, :]]
    db_l = dU[:, :, second[:, None], second[None, :]]
    db_k = dU[:, :, second[:, None], first[None, :]]
    da_l = dU[:, :, first[:, None], second[None, :]]

    derivative = da_k * b_l + a_k * db_l
    derivative = derivative + (db_k * a_l + b_k * da_l) * (first != second).reshape(1, 1, -1, 1)
    return derivative.transpose(-2, -1)


def local_sp_integral_matrix(ri):
    local = ri.new_zeros((*ri.shape[:-1], 100))
    local[..., _SP_LOCAL_OUT.to(device=ri.device)] = ri[..., _SP_LOCAL_RI.to(device=ri.device)]
    return local.view(*ri.shape[:-1], 10, 10)


def local_xh_integral_vector(riXH):
    local = riXH.new_zeros((*riXH.shape[:-1], 10))
    local[..., _SP_XH_LOCAL_OUT.to(device=riXH.device)] = riXH[
        ..., _SP_XH_LOCAL_RI.to(device=riXH.device)
    ]
    return local


# The 10 unique AO products (ab) of one atom, in the order of _SP_PAIR_FIRST/_SECOND, regrouped by tensor rank:
# [ss] [px s, py s, pz s] [px px, py px, py py, pz px, pz py, pz pz]. A rotation preserves the rank, so the
# 10x10 rotation of the two-center integrals is block diagonal (1 + 3 + 6). Batched matrix products of that
# size are ~30x cheaper per matrix on CPU below 8x8 than at 10x10, so the blocks are multiplied separately.
_RANK_ORDER = torch.tensor([0, 1, 3, 6, 2, 4, 5, 7, 8, 9], dtype=torch.long)
_RANK_INVERSE = torch.argsort(_RANK_ORDER)
_RANK_BLOCKS = (slice(0, 1), slice(1, 4), slice(4, 10))


def block_sandwich(A, W, B):
    """
    ``A @ W @ B^T`` over the last two dimensions (10x10), for ``A`` and ``B`` that are block diagonal in the
    (ss | ps | pp) ranks of the standard AO-pair order, such as the pair rotation matrices and their
    derivatives. Leading dimensions broadcast.
    """
    perm = _RANK_ORDER.to(W.device)
    inverse = _RANK_INVERSE.to(W.device)

    def diagonal_blocks(M):
        Mg = M[..., perm[:, None], perm[None, :]]
        return [Mg[..., a, a].contiguous() for a in _RANK_BLOCKS]

    Ab = diagonal_blocks(A)
    Bb = Ab if B is A else diagonal_blocks(B)
    Wg = W[..., perm[:, None], perm[None, :]]

    rows = []
    for a, Aa in zip(_RANK_BLOCKS, Ab):
        row = [(Aa @ Wg[..., a, b]) @ Bj.transpose(-1, -2) for b, Bj in zip(_RANK_BLOCKS, Bb)]
        rows.append(torch.cat(row, dim=-1))
    return torch.cat(rows, dim=-2)[..., inverse[:, None], inverse[None, :]]


def block_matvec(A, v):
    """``A @ v`` over the last dimensions for a block-diagonal 10x10 ``A`` and a vector ``v`` of length 10."""
    perm = _RANK_ORDER.to(v.device)
    inverse = _RANK_INVERSE.to(v.device)
    Ag = A[..., perm[:, None], perm[None, :]]
    vg = v[..., perm]
    out = [(Ag[..., a, a] @ vg[..., a].unsqueeze(-1)).squeeze(-1) for a in _RANK_BLOCKS]
    return torch.cat(out, dim=-1)[..., inverse]


def _rotate_sp_integrals_kernel(xij_xh, xij_xx, riXH, ri):
    local = local_sp_integral_matrix(ri)
    local_xh = local_xh_integral_vector(riXH)

    transform = _pair_rotation_matrix(rotate_to_bond_frame(-xij_xx))
    w = block_sandwich(transform, local, transform)

    transform_xh = _pair_rotation_matrix(rotate_to_bond_frame(-xij_xh))
    wXH = block_matvec(transform_xh, local_xh)
    return wXH, w.reshape(-1, 100)


def rotate_to_bond_frame(v, calculate_gradient=False):
    """Rotation matrices (n, 3, 3) whose rows are the unit vector v and two perpendicular axes (right-handed).

    The integrals are axially symmetric about the bond, so any perpendicular axes give the same energy. They are built
    from the coordinate axis least aligned with v, so the frame is well conditioned for every direction. It jumps by a
    rotation about v only where two components of v tie in magnitude, which leaves energies and derivatives unchanged.

    With calculate_gradient also returns dRdv[n, b, i, j] = d rot[n, i, j] / d v[n, b] for unit v.
    """
    axis = v.detach().abs().argmin(dim=1)
    axis_unit = torch.nn.functional.one_hot(axis, 3).to(v.dtype)
    v_axis = (axis_unit * v).sum(dim=1, keepdim=True)
    e1 = axis_unit - v_axis * v
    e1_norm = torch.sqrt((e1 * e1).sum(dim=1, keepdim=True))
    e1 = e1 / e1_norm
    rot = torch.stack((v, e1, torch.cross(v, e1, dim=1)), dim=1)
    if not calculate_gradient:
        return rot

    # b indexes the component of v that is varied
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(v.shape[0], 3, 3)
    de1 = (
        -(v_axis / e1_norm)[:, None] * eye
        - (axis_unit / e1_norm)[:, :, None] * v[:, None]
        + ((v_axis * axis_unit - v_axis**2 * v) / e1_norm**2)[:, :, None] * e1[:, None]
    )
    de2 = torch.cross(eye, e1[:, None].expand_as(de1), dim=2) + torch.cross(v[:, None].expand_as(de1), de1, dim=2)
    return rot, torch.stack((eye, de1, de2), dim=2)

